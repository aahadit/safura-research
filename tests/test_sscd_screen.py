import numpy as np
import pandas as pd

from btf import screen, sscd


def test_max_sim_and_pairs_above():
    rng = np.random.default_rng(0)
    D = rng.normal(size=(6, 8, 16)).astype(np.float32)
    D /= np.linalg.norm(D, axis=2, keepdims=True)
    D[3, 2] = D[1, 0]                      # image 3 under transform 2 equals image 1
    sim, arg = sscd.max_sim(D[:, 0], D)
    assert abs(sim[1, 3] - 1) < 1e-5 and arg[1, 3] == 2
    np.fill_diagonal(sim, -1)
    p = sscd.pairs_above(sim, arg, 0.99, same=True)
    assert list(zip(p.i, p.j)) == [(1, 3)]


def test_statuses_and_choose():
    E = pd.DataFrame({"relpath": list("abcdef"), "label": ["glioma", "glioma", "notumor", "notumor", "glioma", "pituitary"]})
    group = np.array([0, 0, 1, 1, 2, 3])
    E.loc[3, "label"] = "glioma"              # group 1 now has two labels
    out = screen.statuses(E, [4], group)
    assert out.status.tolist() == ["primary", "copy_within_set", "group_with_two_labels", "group_with_two_labels",
                                   "kaggle_copy", "primary"]
    name, choice = screen.choose({"x": out}, ["glioma", "pituitary"], min_class=1)
    assert name == "x" and choice["x"]["primary_images"] == 2
