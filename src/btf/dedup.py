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


# ---------------------------------------------------------------------------
# Crop-aligned similarity (added after the first Kaggle run, 2 Dec 2026).
# On MRI, NCC of 56 px whole-image thumbnails is high for almost any two axial
# slices (same dark background, same oval head), so it barely separates copies
# from different scans. These measures compare the head only, cropped and squared
# (btf.preprocess.brain_square), at 128 px, under the best of the 8 flips/rotations:
#   rank_corr  correlation of histogram-equalized images: ignores brightness and
#              contrast changes, which augmented copies often carry;
#   grad_corr  correlation of gradient magnitude: follows anatomy edges, so it
#              drops when the slice level or the patient differs.

def _apply_batch(x: np.ndarray, t: str) -> np.ndarray:
    """The 2-D transforms of `_apply`, on a batch of shape (n, S, S)."""
    return {
        "id": lambda a: a,
        "fliplr": lambda a: a[:, :, ::-1],
        "flipud": lambda a: a[:, ::-1, :],
        "rot90": lambda a: np.rot90(a, 1, axes=(1, 2)),
        "rot180": lambda a: np.rot90(a, 2, axes=(1, 2)),
        "rot270": lambda a: np.rot90(a, 3, axes=(1, 2)),
        "transpose": lambda a: a.transpose(0, 2, 1),
        "antitranspose": lambda a: np.rot90(a, 2, axes=(1, 2)).transpose(0, 2, 1),
    }[t](x)


def _crop_one(path: Path, size: int) -> tuple[np.ndarray, list[int]]:
    from .preprocess import brain_square
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"))
    sq = brain_square(gray, size=size)
    g64 = np.asarray(Image.fromarray(sq).resize((64, 64), Image.LANCZOS))
    hashes = [_phash64(np.ascontiguousarray(_apply(g64, t))) for t in TRANSFORMS]
    return sq, hashes


def crop_features(root: Path, relpaths: list[str], size: int = 128, workers: int = 4, progress=None):
    """Per image: head-cropped square (uint8, size x size) and its 8 pHashes."""
    root = Path(root)
    sq = np.zeros((len(relpaths), size, size), dtype=np.uint8)
    hashes = np.zeros((len(relpaths), len(TRANSFORMS)), dtype=np.uint64)
    with ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(_crop_one, root / r, size) for r in relpaths]
        for k, f in enumerate(futures):
            sq[k], hashes[k] = f.result()
            if progress and k % 500 == 0:
                progress(k, len(relpaths))
    return sq, hashes


def _crop_one_v2(path: Path, size: int):
    from . import headcrop
    from .preprocess import brain_bbox
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"))
    sq, m, info = headcrop.crop_and_mask(gray)
    sq_r = np.asarray(Image.fromarray(sq).resize((size, size), Image.LANCZOS))
    m_r = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 0
    g64 = np.asarray(Image.fromarray(sq_r).resize((64, 64), Image.LANCZOS))
    hashes = [_phash64(np.ascontiguousarray(_apply(g64, t))) for t in TRANSFORMS]
    y0, y1, x0, x1 = brain_bbox(np.pad(gray, 5))          # what the old crop (version 1) kept
    info["old_area_share"] = (y1 - y0) * (x1 - x0) / ((gray.shape[0] + 10) * (gray.shape[1] + 10))
    return sq_r, m_r, hashes, info


def crop_features_v2(root: Path, relpaths: list[str], size: int = 128, workers: int = 4, progress=None):
    """As crop_features, with the version-2 head crop (btf.headcrop). Returns (sq, masks, hashes, info) where
    info has crop_area_share and crop_aspect of the new crop and old_area_share of the version-1 crop."""
    import pandas as pd
    root = Path(root)
    sq = np.zeros((len(relpaths), size, size), dtype=np.uint8)
    masks = np.zeros((len(relpaths), size, size), dtype=bool)
    hashes = np.zeros((len(relpaths), len(TRANSFORMS)), dtype=np.uint64)
    info = []
    with ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(_crop_one_v2, root / r, size) for r in relpaths]
        for k, f in enumerate(futures):
            sq[k], masks[k], hashes[k], inf = f.result()
            info.append(inf)
            if progress and k % 500 == 0:
                progress(k, len(relpaths))
    return sq, masks, hashes, pd.DataFrame(info)


def unit_maps(sq: np.ndarray, kind: str, masks: np.ndarray | None = None) -> np.ndarray:
    """Zero-mean, unit-norm maps (n, S, S) float32 of the inside of the head only.

    'rank': rank of each pixel's intensity among the head's pixels (so brightness and
            contrast changes do not matter);
    'grad': Sobel gradient magnitude, 3 px inside the head outline (the outline itself
            is shared by nearly every slice and would dominate).
    Pixels outside are set to the inside mean, so after centring they contribute nothing
    and two heads are compared on their interiors. `masks` (from crop_features_v2) replaces the
    version-1 head mask, which on bright-tumor images could select the tumor only.
    """
    from scipy import ndimage
    from scipy.stats import rankdata
    from .preprocess import head_mask
    out = np.empty(sq.shape, dtype=np.float32)
    for k, a in enumerate(sq):
        m = masks[k] if masks is not None else head_mask(a, sigma=1.0)
        if m.sum() < 0.05 * m.size:
            m = np.ones_like(m)
        if kind == "rank":
            v = np.zeros(a.shape, dtype=np.float32)
            v[m] = rankdata(a[m]) / m.sum()
        elif kind == "grad":
            f = a.astype(np.float32)
            v = np.hypot(ndimage.sobel(f, 0), ndimage.sobel(f, 1))
            inner = ndimage.binary_erosion(m, iterations=3)
            m = inner if inner.sum() >= 0.02 * m.size else m
        else:
            raise ValueError(kind)
        v[~m] = v[m].mean()
        v = v - v.mean()
        n = np.linalg.norm(v)
        out[k] = v / n if n > 0 else v
    return out


def best_transform_corr(i: np.ndarray, j: np.ndarray, U: np.ndarray, batch: int = 2048):
    """For each pair, the largest correlation of U[i] with U[j] under the 8 transforms, and which."""
    best = np.full(len(i), -2.0, dtype=np.float32)
    arg = np.zeros(len(i), dtype=np.int8)
    for s in range(0, len(i), batch):
        a, b = U[i[s:s + batch]], U[j[s:s + batch]]
        for t, name in enumerate(TRANSFORMS):
            c = np.einsum("nxy,nxy->n", a, _apply_batch(b, name))
            sl = slice(s, s + len(c))
            better = c > best[sl]
            best[sl] = np.where(better, c, best[sl])
            arg[sl] = np.where(better, t, arg[sl])
    return best, np.array(TRANSFORMS)[arg]


def corr_at(i: np.ndarray, j: np.ndarray, U: np.ndarray, transforms: np.ndarray, batch: int = 2048) -> np.ndarray:
    """Correlation of U[i] with U[j] under each pair's given transform."""
    out = np.empty(len(i), dtype=np.float32)
    transforms = np.asarray(transforms)
    for name in TRANSFORMS:
        idx = np.nonzero(transforms == name)[0]
        for s in range(0, len(idx), batch):
            k = idx[s:s + batch]
            out[k] = np.einsum("nxy,nxy->n", U[i[k]], _apply_batch(U[j[k]], name))
    return out


def min_hamming(i: np.ndarray, j: np.ndarray, hashes: np.ndarray) -> np.ndarray:
    """Smallest pHash distance between image i (as stored) and image j under any of its 8 flips/rotations."""
    x = np.bitwise_xor(hashes[i, 0][:, None], hashes[j, :])
    bits = np.unpackbits(x.astype(">u8").view(np.uint8).reshape(len(i), x.shape[1], 8), axis=2)
    return bits.sum(2).min(1).astype(int)


def capped_pairs(hashes: np.ndarray, max_dist: int, cap: int) -> tuple[pd.DataFrame, int]:
    """Candidate pairs within one hash set at distance <= max_dist; if more than `cap`, the distance is
    lowered until they fit. Returns (pairs, distance used)."""
    p = candidate_pairs(hashes[:, 0], hashes, max_dist=max_dist, same=True)
    used = max_dist
    if len(p) > cap:
        cum = p["hamming"].value_counts().sort_index().cumsum()
        used = int(cum[cum <= cap].index.max())
        p = p[p["hamming"] <= used]
    return p.reset_index(drop=True), used
