"""Cheng et al. Figshare release (3,064 T1-CE slices, 233 patients): read the .mat files, export images
for matching, and link Kaggle images to their source slice, patient and tumor mask (protocol, Data step 8).

Each .mat file is MATLAB v7.3 (HDF5) with a struct `cjdata`: label (1 meningioma, 2 glioma, 3 pituitary),
PID (patient ID as character codes), image (int16), tumorBorder, tumorMask. h5py returns MATLAB arrays
transposed, so image and mask are transposed back to MATLAB's orientation; matching under the 8
flips/rotations makes the result independent of this choice, and image and mask always share it.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .dedup import _apply

LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def read_mat(path: Path) -> dict:
    import h5py
    with h5py.File(path, "r") as f:
        cj = f["cjdata"]
        image = np.array(cj["image"]).T
        mask = np.array(cj["tumorMask"]).T.astype(bool)
        label = int(np.array(cj["label"]).ravel()[0])
        pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).ravel()).strip()
    return {"image": image, "mask": mask, "label": LABELS.get(label, f"unknown_{label}"), "pid": pid}


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Min-max to 0..255. Matching scores (rank, NCC, pHash) do not depend on this linear choice."""
    x = image.astype(np.float64)
    lo, hi = x.min(), x.max()
    return np.zeros(x.shape, np.uint8) if hi <= lo else np.round(255 * (x - lo) / (hi - lo)).astype(np.uint8)


def mask_of(root: Path, relpath: str) -> np.ndarray:
    return read_mat(Path(root) / relpath)["mask"]


def _export_one(src: Path, dst: Path) -> dict:
    d = read_mat(src)
    Image.fromarray(to_uint8(d["image"])).save(dst)
    ys, xs = np.nonzero(d["mask"])
    bbox = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if len(ys) else (0, 0, 0, 0)
    return {"pid": d["pid"], "label": d["label"], "height": d["image"].shape[0], "width": d["image"].shape[1],
            "mask_area": int(d["mask"].sum()), "mask_bbox": "%d,%d,%d,%d" % bbox}


def export(root: Path, relpaths: list[str], out_dir: Path, workers: int = 4, progress=None) -> pd.DataFrame:
    """Write each slice as an 8-bit PNG (named by its .mat stem) and return the slice index."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    order = sorted(relpaths, key=lambda r: (len(Path(r).stem), Path(r).stem))
    rows = []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_export_one, root / r, out_dir / f"{Path(r).stem}.png") for r in order]
        for k, (r, f) in enumerate(zip(order, futs)):
            rows.append({"mat": r, "png": f"{Path(r).stem}.png", **f.result()})
            if progress and k % 500 == 0:
                progress(k, len(order))
    return pd.DataFrame(rows)


def pixel_ncc(kaggle_root: Path, k_relpaths, fig_dir: Path, f_pngs, transforms) -> np.ndarray:
    """Full-resolution correlation of each Kaggle image with its Figshare slice (transform applied to the
    slice; slice resized to the Kaggle image's size when they differ). Near 1 means the same pixels,
    so the slice's mask fits the Kaggle image after the same transform."""
    out = np.full(len(k_relpaths), np.nan, dtype=np.float32)
    for n, (kr, fp, t) in enumerate(zip(k_relpaths, f_pngs, transforms)):
        a = np.asarray(Image.open(Path(kaggle_root) / kr).convert("L"), dtype=np.float32)
        b = _apply(np.asarray(Image.open(Path(fig_dir) / fp).convert("L")), t)
        if b.shape != a.shape:
            b = np.asarray(Image.fromarray(b).resize((a.shape[1], a.shape[0]), Image.BILINEAR))
        a = a.ravel() - a.mean()
        b = b.astype(np.float32).ravel()
        b = b - b.mean()
        den = np.linalg.norm(a) * np.linalg.norm(b)
        out[n] = float(a @ b / den) if den > 0 else np.nan
    return out


def units(group_id: pd.Series, pid_sets: pd.Series) -> pd.Series:
    """Join copy groups that share a patient: a unit is a set of images that must stay on one side of
    a split. `pid_sets` holds, per image, the set of patients its matches point to (empty if none)."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g, ps in zip(group_id, pid_sets):
        find(("g", g))
        for p in ps:
            ra, rb = find(("g", g)), find(("p", p))
            if ra != rb:
                parent[rb] = ra
    roots = [find(("g", g)) for g in group_id]
    codes = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return pd.Series([f"u{codes[r]:05d}" for r in roots], index=group_id.index)


def pid_root(pid: str) -> str:
    """Patient ID without a trailing letter suffix: 'MR029209E' and 'MR029209G' -> 'MR029209'.
    Notebook 03b showed images under such sibling IDs that are the same slice, so siblings are treated as
    one patient (if they are in fact different people, the cost is only a coarser split)."""
    m = re.match(r"^(.*\d)[A-Za-z]+$", pid or "")
    return m.group(1) if m else (pid or "")
