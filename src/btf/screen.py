"""External screen (protocol Data step 9), shared by notebooks 03 and 03b.

An external image is out if it is a copy of any Kaggle image (copy rule of notebook 01) or lies in the guard
band (head-crop rank >= guard). Within the set, copies are joined; a group with two labels is dropped and one
image per remaining group is kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import dedup


def _min_ham(a0: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(a0[:, None], b)
    return np.unpackbits(x.astype(">u8").view(np.uint8).reshape(len(a0), b.shape[1], 8), axis=2).sum(2).min(1)


def score_pairs(A: dict, B: dict, cand_max: int, same: bool, hamming_max: int, ncc_min: float) -> pd.DataFrame:
    """A, B: dicts with hashes (n,8), thumbs (n,s,s), hcrop (n,8), U (n,S,S) rank maps. Pairs (i in A, j in B)."""
    c1 = dedup.candidate_pairs(A["hashes"][:, 0], B["hashes"], max_dist=cand_max, same=same)
    c1["ncc"] = dedup.ncc(c1, A["thumbs"], B["thumbs"])
    c2 = dedup.candidate_pairs(A["hcrop"][:, 0], B["hcrop"], max_dist=cand_max, same=same)
    c = pd.concat([c1[["i", "j"]], c2[["i", "j"]]]).drop_duplicates().reset_index(drop=True)
    c = c.merge(c1[["i", "j", "ncc"]], on=["i", "j"], how="left")
    i, j = c.i.to_numpy(), c.j.to_numpy()
    c["d_whole"] = _min_ham(A["hashes"][i, 0], B["hashes"][j])
    c["d_crop"] = _min_ham(A["hcrop"][i, 0], B["hcrop"][j])
    if same:
        c["rank"], c["transform"] = dedup.best_transform_corr(i, j, A["U"])
    else:
        U = np.concatenate([A["U"], B["U"]])
        c["rank"], c["transform"] = dedup.best_transform_corr(i, j + len(A["U"]), U)
    c["whole_ok"] = (c.d_whole <= hamming_max) & (c.ncc.fillna(-1) >= ncc_min)
    return c


def statuses(E: pd.DataFrame, out_idx, group: np.ndarray) -> pd.DataFrame:
    """Status per image: kaggle_copy > group_with_two_labels > copy_within_set > primary."""
    E = E.copy()
    E["kaggle_copy"] = E.index.isin(out_idx)
    E["group"] = group
    E["group_size"] = E.groupby("group").relpath.transform("size")
    two = E.groupby("group").label.nunique()
    E["status"] = "primary"
    E.loc[E.group.isin(two[two > 1].index), "status"] = "group_with_two_labels"
    E.loc[E.kaggle_copy, "status"] = "kaggle_copy"
    keep = E[E.status == "primary"].sort_values("relpath").drop_duplicates("group").index
    E.loc[(E.status == "primary") & ~E.index.isin(keep), "status"] = "copy_within_set"
    return E


def table(screens: dict, labels: list) -> pd.DataFrame:
    rows = []
    cols = ["kaggle_copy", "group_with_two_labels", "copy_within_set", "primary"]
    for n, E in screens.items():
        t = pd.crosstab(E.label, E.status).reindex(index=labels, columns=cols, fill_value=0)
        t.insert(0, "images", E.label.value_counts().reindex(labels, fill_value=0))
        t["kaggle_copy_pct"] = (100 * t.kaggle_copy / t.images.where(t.images > 0)).round(1)
        t.index = pd.MultiIndex.from_product([[n], t.index], names=["dataset", "label"])
        rows.append(t)
    return pd.concat(rows)


def choose(screens: dict, labels: list, min_class: int) -> tuple[str | None, dict]:
    choice = {}
    for n, E in screens.items():
        prim = E[E.status == "primary"].label.value_counts().reindex(labels, fill_value=0)
        choice[n] = {"primary_images": int(prim.sum()), "min_class": int(prim.min()),
                     "qualifies": bool(prim.min() >= min_class)}
    qual = {n: c for n, c in choice.items() if c["qualifies"]}
    return (max(qual, key=lambda n: qual[n]["primary_images"]) if qual else None), choice
