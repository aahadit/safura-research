import numpy as np
import pandas as pd

from btf import splits


def _units(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for lab, n_units in (("glioma", 40), ("meningioma", 60), ("notumor", 120), ("pituitary", 35)):
        for u in range(n_units):
            size = int(rng.choice([1, 1, 2, 3, 5, 20, 60]))
            rows += [{"unit_id": f"{lab[:2]}{u}", "label": lab}] * size
    return pd.DataFrame(rows)


def test_split_is_disjoint_stratified_and_reproducible():
    df = _units()
    s = splits.make_split(df, 0.20, 0.15, seed=2026)
    assert (df.assign(s=s).groupby("unit_id").s.nunique() == 1).all()
    for lab, g in df.assign(s=s).groupby("label"):
        share = (g.s == "test").mean()
        assert abs(share - 0.20) < 0.03, (lab, share)
        dev = g[g.s != "test"]
        assert abs((dev.s == "val").mean() - 0.15) < 0.04
    assert (s == splits.make_split(df, 0.20, 0.15, seed=2026)).all()
    assert not (s == splits.make_split(df, 0.20, 0.15, seed=7)).all()


def test_folds_balanced_and_units_whole():
    df = _units(1)
    f = splits.make_folds(df, 5, seed=2026)
    assert (df.assign(f=f).groupby("unit_id").f.nunique() == 1).all()
    for lab, g in df.assign(f=f).groupby("label"):
        counts = g.f.value_counts().reindex(range(5), fill_value=0)
        assert counts.max() - counts.min() <= g.groupby("unit_id").size().max()


def test_join_units():
    u = pd.Series(["a", "a", "b", "c", "d"])
    out = splits.join_units(u, np.array([1, 3]), np.array([2, 4]))
    assert out[0] == out[1] == out[2] and out[3] == out[4] and out[0] != out[3]
