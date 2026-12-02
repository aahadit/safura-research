"""Step 2-3: read every image once, then find exact and near-duplicate pairs.

One pass over the images (`scan`) gives, per image:
  - simple statistics for the audit (size, mean, SD, whether it is in colour);
  - a digest of the decoded grayscale pixels (exact duplicates, even re-encoded);
  - 64-bit perceptual hashes (pHash) of the image under the 8 flips and rotations;
  - a 56 x 56 grayscale thumbnail for normalized cross-correlation (NCC).

Near-duplicates are found in two stages (protocol, Data step 4): a pHash Hamming
distance at most HAMMING_MAX under any of the 8 flips/rotations gives a candidate,
and NCC of the thumbnails at least NCC_MIN verifies it. Verified pairs and exact
duplicates are joined into groups (union-find); `clean` applies the protocol's rules.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

THUMB = 56
# The 8 symmetries of a square. A copy that was flipped or rotated is still the same scan.
TRANSFORMS = ("id", "fliplr", "flipud", "rot90", "rot180", "rot270", "transpose", "antitranspose")


def _apply(a: np.ndarray, t: str) -> np.ndarray:
    return {
        "id": lambda x: x,
        "fliplr": np.fliplr,
        "flipud": np.flipud,
        "rot90": lambda x: np.rot90(x, 1),
        "rot180": lambda x: np.rot90(x, 2),
        "rot270": lambda x: np.rot90(x, 3),
        "transpose": lambda x: x.T,
        "antitranspose": lambda x: np.rot90(x, 2).T,
    }[t](a)


def _phash64(gray64: np.ndarray) -> int:
    import imagehash
    bits = imagehash.phash(Image.fromarray(gray64)).hash.flatten()
    return int(np.packbits(bits.astype(np.uint8)).view(">u8")[0])


def _scan_one(path: Path) -> dict:
    with Image.open(path) as im:
        mode = im.mode
        rgb = np.asarray(im.convert("RGB"))
        gray_img = im.convert("L")
    gray = np.asarray(gray_img)
    small = rgb[:: max(1, rgb.shape[0] // 64), :: max(1, rgb.shape[1] // 64)].astype(np.int16)
    is_color = bool(np.abs(small[..., 0] - small[..., 1]).max() > 8 or np.abs(small[..., 1] - small[..., 2]).max() > 8)
    g64 = np.asarray(gray_img.resize((64, 64), Image.LANCZOS))
    thumb = np.asarray(gray_img.resize((THUMB, THUMB), Image.BOX))
    digest = hashlib.sha256(np.ascontiguousarray(gray).tobytes() + str(gray.shape).encode()).hexdigest()
    return {
        "mode": mode,
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "dark_frac": float((gray < 10).mean()),
        "is_color": is_color,
        "pixel_sha256": digest,
        "hashes": [_phash64(np.ascontiguousarray(_apply(g64, t))) for t in TRANSFORMS],
        "thumb": thumb,
    }


def scan(root: Path, relpaths: list[str], workers: int = 4, progress=None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Read each image once. Returns (stats table, hashes N x 8 uint64, thumbs N x 56 x 56 uint8)."""
    root = Path(root)
    out = [None] * len(relpaths)
    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(_scan_one, root / r): i for i, r in enumerate(relpaths)}
        for k, f in enumerate(futures):
            out[futures[f]] = f.result()
            if progress and k % 500 == 0:
                progress(k, len(relpaths))
    hashes = np.array([o.pop("hashes") for o in out], dtype=np.uint64)
    thumbs = np.stack([o.pop("thumb") for o in out]).astype(np.uint8)
    stats = pd.DataFrame(out)
    stats.insert(0, "relpath", relpaths)
    return stats, hashes, thumbs


def _bits(h: np.ndarray) -> np.ndarray:
    return np.unpackbits(h.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1).astype(np.float32)


def candidate_pairs(hash_a: np.ndarray, hashes_b: np.ndarray, max_dist: int, same: bool,
                    block: int = 1024) -> pd.DataFrame:
    """Pairs (i in A, j in B) whose pHash distance, minimised over the 8 transforms of j, is <= max_dist.

    hash_a: N_A untransformed hashes. hashes_b: N_B x 8 hashes (TRANSFORMS order).
    same=True means A and B are the same set: only i < j is kept.
    """
    A = _bits(hash_a)
    na = A.sum(1)
    Bs = [_bits(hashes_b[:, t]) for t in range(len(TRANSFORMS))]
    nbs = [B.sum(1) for B in Bs]
    rows = []
    for s in range(0, len(A), block):
        a, n_a = A[s:s + block], na[s:s + block]
        best = np.full((len(a), len(Bs[0])), 1e9, dtype=np.float32)
        arg = np.zeros(best.shape, dtype=np.int8)
        for t, (B, nb) in enumerate(zip(Bs, nbs)):
            d = n_a[:, None] + nb[None, :] - 2.0 * (a @ B.T)
            better = d < best
            best[better], arg[better] = d[better], t
        ii, jj = np.nonzero(best <= max_dist)
        ii = ii + s
        if same:
            keep = jj > ii
            ii, jj = ii[keep], jj[keep]
        for i, j in zip(ii, jj):
            rows.append((int(i), int(j), int(round(best[i - s, j])), TRANSFORMS[arg[i - s, j]]))
    return pd.DataFrame(rows, columns=["i", "j", "hamming", "transform"])


def ncc(pairs: pd.DataFrame, thumbs_a: np.ndarray, thumbs_b: np.ndarray) -> np.ndarray:
    """Normalized cross-correlation of each pair's thumbnails, with the pair's transform applied to j."""
    def unit(x):
        x = x.astype(np.float32).ravel()
        x = x - x.mean()
        n = np.linalg.norm(x)
        return x / n if n > 0 else x
    out = np.empty(len(pairs), dtype=np.float32)
    for k, (i, j, t) in enumerate(zip(pairs["i"], pairs["j"], pairs["transform"])):
        out[k] = float(unit(thumbs_a[i]) @ unit(_apply(thumbs_b[j], t)))
    return out


class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def groups(n: int, pixel_sha256: pd.Series, verified: pd.DataFrame) -> np.ndarray:
    """Group id (0..G-1, ordered by first member) for each image: exact duplicates and verified pairs."""
    uf = _UnionFind(n)
    first: dict[str, int] = {}
    for idx, d in enumerate(pixel_sha256):
        if d in first:
            uf.union(first[d], idx)
        else:
            first[d] = idx
    for i, j in zip(verified["i"], verified["j"]):
        uf.union(int(i), int(j))
    roots = [uf.find(i) for i in range(n)]
    order = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([order[r] for r in roots])


def clean(manifest: pd.DataFrame, group_ids: np.ndarray) -> pd.DataFrame:
    """Apply the protocol's cleaning rules (Data step 5). The Testing folder is never changed.

    - a Training image whose group contains any Testing image is dropped (dup_of_test);
    - a Training image in a group with more than one label is dropped (mixed_label_group);
    - a Testing image in a mixed-label group is kept and flagged;
    - one Testing image per group is marked test_rep, for the one-image-per-group test analysis.
    """
    df = manifest[["relpath", "split", "label"]].copy()
    df["group_id"] = [f"g{g:05d}" for g in group_ids]
    g = df.groupby("group_id")
    df["group_size"] = g["relpath"].transform("size")
    df["group_n_test"] = g["split"].transform(lambda s: int((s == "test").sum()))
    df["group_labels"] = g["label"].transform(lambda s: "+".join(sorted(set(s))))
    mixed = df["group_labels"].str.contains(r"\+")
    is_train = df["split"] == "train"
    reasons = []
    for tr, mx, nt in zip(is_train, mixed, df["group_n_test"]):
        r = []
        if tr and nt > 0:
            r.append("dup_of_test")
        if tr and mx:
            r.append("mixed_label_group")
        reasons.append(";".join(r))
    df["drop_reason"] = reasons
    df["keep_train"] = is_train & (df["drop_reason"] == "")
    df["test_flag"] = np.where((df["split"] == "test") & mixed, "mixed_label_group", "")
    test = df[df["split"] == "test"].sort_values("relpath")
    reps = set(test.drop_duplicates("group_id")["relpath"])
    df["test_rep"] = df["relpath"].isin(reps)
    return df
