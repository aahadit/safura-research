"""Walk an extracted dataset and record every image: split, label, size, digest.

Labels and splits are read from folder names only (never from file names), so
'Training/glioma/x.jpg', 'train/Glioma/x.jpg' and 'Raw Data/Glioma/x.jpg' all map
to the same fields. A folder that names no known class stops the inventory.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from PIL import Image

from .hashing import file_digest

IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LABELS = ("glioma", "meningioma", "notumor", "pituitary")


def _norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def label_of(folder: str) -> str | None:
    n = _norm(folder)
    # 'no tumor' first: its normalized form contains 'tumor' but none of the tumor names
    if n in {"notumor", "notumour", "notumors", "normal", "healthy", "nontumor", "notumorimages"} \
            or n.startswith("notum") or n.startswith("healthy") or n.startswith("normal"):
        return "notumor"
    if "glioma" in n:
        return "glioma"
    if "mening" in n:
        return "meningioma"
    if "pituit" in n:
        return "pituitary"
    return None


def split_of(folder: str) -> str | None:
    n = _norm(folder)
    if n in {"training", "train"}:
        return "train"
    if n in {"testing", "test"}:
        return "test"
    if n in {"validation", "val", "valid"}:
        return "val"
    return None


def _skip(rel: Path) -> bool:
    return any(part.startswith(".") or part == "__MACOSX" for part in rel.parts)


def inventory(root: Path, dataset: str, with_digest: bool = True,
              ignore: tuple[str, ...] | list[str] = ()) -> pd.DataFrame:
    """One row per image under `root`. Raises if any image's folders name no class.

    `ignore` lists file names the dataset ships that are not data (e.g. the authors'
    charts). Files that are not images are counted by extension in
    df.attrs["skipped"], so a short count can be traced to its cause.
    """
    root = Path(root)
    ignore = set(ignore)
    rows, unlabeled, ignored = [], [], []
    skipped: dict[str, int] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if _skip(rel):
            continue
        if p.name in ignore:
            ignored.append(rel.as_posix())
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            ext = p.suffix.lower() or "(none)"
            skipped[ext] = skipped.get(ext, 0) + 1
            continue
        folders = rel.parts[:-1]
        labels = [l for l in (label_of(f) for f in folders) if l]
        splits = [s for s in (split_of(f) for f in folders) if s]
        if len(set(labels)) != 1:
            unlabeled.append(rel.as_posix())
            continue
        row = {
            "dataset": dataset,
            "split": splits[-1] if splits else "all",
            "label": labels[-1],
            "relpath": rel.as_posix(),
            "bytes": p.stat().st_size,
            "sha256": file_digest(p) if with_digest else "",
        }
        try:
            with Image.open(p) as im:
                row.update(width=im.width, height=im.height, mode=im.mode, format=im.format, error="")
        except Exception as e:  # unreadable image: keep the row, record why
            row.update(width=-1, height=-1, mode="", format="", error=str(e)[:200])
        rows.append(row)
    if unlabeled:
        sample = "\n  ".join(unlabeled[:10])
        raise ValueError(f"{dataset}: {len(unlabeled)} images with no single class folder, e.g.\n  {sample}")
    if not rows:
        raise ValueError(f"{dataset}: no images found under {root}")
    df = pd.DataFrame(rows)
    df.attrs["skipped"] = dict(sorted(skipped.items()))
    df.attrs["ignored"] = ignored
    return df


def count_table(df: pd.DataFrame) -> pd.DataFrame:
    t = df.pivot_table(index="split", columns="label", values="relpath", aggfunc="count", fill_value=0)
    t["total"] = t.sum(axis=1)
    return t


def check_counts(df: pd.DataFrame, expected: dict[str, dict[str, int]]) -> list[str]:
    """Compare split x label counts with `expected`; return the mismatches (empty = pass)."""
    got = df.groupby(["split", "label"]).size().to_dict()
    problems = []
    for split, per_label in expected.items():
        for label, n in per_label.items():
            g = got.get((split, label), 0)
            if g != n:
                problems.append(f"{split}/{label}: found {g}, expected {n}")
    extra = {k: v for k, v in got.items() if k[0] not in expected or k[1] not in expected.get(k[0], {})}
    for (split, label), n in sorted(extra.items()):
        problems.append(f"{split}/{label}: {n} images not in the expected table")
    return problems


def check_split_totals(df: pd.DataFrame, expected: dict[str, int]) -> list[str]:
    got = df.groupby("split").size().to_dict()
    problems = [f"{s}: found {got.get(s, 0)}, expected {n}" for s, n in expected.items() if got.get(s, 0) != n]
    problems += [f"{s}: {n} images in an unexpected split" for s, n in got.items() if s not in expected]
    return problems


def list_files(root: Path, suffix: str) -> pd.DataFrame:
    """Plain file list (used for the Figshare .mat files)."""
    root = Path(root)
    rows = [{"relpath": p.relative_to(root).as_posix(), "bytes": p.stat().st_size, "sha256": file_digest(p)}
            for p in sorted(root.rglob(f"*{suffix}"))
            if p.is_file() and not _skip(p.relative_to(root))]
    return pd.DataFrame(rows)
