"""Patient- and copy-level splits (decision of 10 Dec 2026: the official Kaggle Testing folder shares
patients with Training, so all 7,023 images are pooled and split by unit).

A unit is a set of images that must stay on one side of every split: copy groups (notebook 01) joined
by Figshare patient (notebook 02) and by near-matches in the guard band. Units have one label, so the
split is made class by class, which stratifies it exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = ("glioma", "meningioma", "notumor", "pituitary")


def join_units(unit_ids: pd.Series, i: np.ndarray, j: np.ndarray) -> pd.Series:
    """Merge the units of images i[k] and j[k] for every k (positions into unit_ids)."""
    codes, uniq = pd.factorize(unit_ids)
    parent = np.arange(len(uniq))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(codes[np.asarray(i)], codes[np.asarray(j)]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(c) for c in codes])
    order = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return pd.Series([f"u{order[r]:05d}" for r in roots], index=unit_ids.index)


def subset_near(sizes: pd.Series, frac: float, rng: np.random.Generator, tries: int = 4000) -> list:
    """Units whose image count is as close as possible to `frac` of the total: the best prefix over
    `tries` random orders. `sizes` maps unit -> number of images."""
    units, v = sizes.index.to_numpy(), sizes.to_numpy()
    if len(units) == 0:
        return []
    target = frac * v.sum()
    best, best_err = [], np.inf
    for _ in range(tries):
        perm = rng.permutation(len(units))
        cs = np.cumsum(v[perm])
        k = int(np.argmin(np.abs(cs - target)))
        err = abs(cs[k] - target)
        if err < best_err:
            best, best_err = list(units[perm[:k + 1]]), err
            if err == 0:
                break
    return best


def balanced_folds(sizes: pd.Series, k: int, rng: np.random.Generator) -> dict:
    """Assign units to k folds with near-equal image counts: largest unit first, each to the lightest
    fold (ties among equal-sized units broken by a seeded shuffle)."""
    order = sizes.iloc[rng.permutation(len(sizes))].sort_values(ascending=False, kind="stable")
    load = np.zeros(k)
    out = {}
    for u, n in order.items():
        f = int(np.argmin(load))
        out[u] = f
        load[f] += n
    return out


def make_split(df: pd.DataFrame, test_frac: float, val_frac: float, seed: int) -> pd.Series:
    """df: one row per image with columns unit_id, label (excluded images already removed).
    Returns 'train' / 'val' / 'test' per row. Test is `test_frac` of each class's images; validation is
    `val_frac` of what remains."""
    per_unit = df.groupby("unit_id").label.agg(["nunique", "first", "size"])
    assert (per_unit["nunique"] == 1).all(), "a unit has more than one label"
    split = {}
    for c, lab in enumerate(sorted(per_unit["first"].unique())):
        rng = np.random.default_rng([seed, c])
        sizes = per_unit.loc[per_unit["first"] == lab, "size"]
        test = set(subset_near(sizes, test_frac, rng))
        rest = sizes[~sizes.index.isin(test)]
        val = set(subset_near(rest, val_frac, rng))
        for u in sizes.index:
            split[u] = "test" if u in test else "val" if u in val else "train"
    return df.unit_id.map(split)


def make_folds(df: pd.DataFrame, k: int, seed: int) -> pd.Series:
    """k folds over the development pool (train + val), class by class, by unit."""
    per_unit = df.groupby("unit_id").label.agg(["first", "size"])
    fold = {}
    for c, lab in enumerate(sorted(per_unit["first"].unique())):
        fold.update(balanced_folds(per_unit.loc[per_unit["first"] == lab, "size"], k,
                                   np.random.default_rng([seed, 100 + c])))
    return df.unit_id.map(fold)
