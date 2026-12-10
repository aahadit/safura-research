import numpy as np
import pandas as pd
import pytest

from btf import figshare

h5py = pytest.importorskip("h5py")


def test_read_mat_restores_matlab_orientation(tmp_path):
    img = np.arange(12, dtype=np.int16).reshape(3, 4)            # MATLAB view: 3 rows, 4 columns
    mask = np.zeros((3, 4), bool); mask[0, 3] = True
    with h5py.File(tmp_path / "1.mat", "w") as f:              # v7.3 stores the transpose
        cj = f.create_group("cjdata")
        cj["image"], cj["tumorMask"] = img.T, mask.T.astype(np.uint8)
        cj["label"] = np.array([[2.0]])
        cj["PID"] = np.array([[ord(c)] for c in "MR042"], dtype=np.uint16)
    d = figshare.read_mat(tmp_path / "1.mat")
    assert d["label"] == "glioma" and d["pid"] == "MR042"
    assert (d["image"] == img).all() and (d["mask"] == mask).all()
    assert figshare.to_uint8(img).max() == 255 and figshare.to_uint8(img).min() == 0


def test_units_join_groups_of_one_patient():
    g = pd.Series(["g1", "g1", "g2", "g3", "g4"])
    p = pd.Series([["A"], [], ["A"], ["B", "C"], ["C"]])
    u = figshare.units(g, p)
    assert u[0] == u[1] == u[2] and u[3] == u[4] and u[0] != u[3]


def test_pid_root():
    assert figshare.pid_root("MR029209E") == figshare.pid_root("MR029209G") == "MR029209"
    assert figshare.pid_root("101127") == "101127" and figshare.pid_root("MR052550") == "MR052550"
    assert figshare.pid_root("") == ""
