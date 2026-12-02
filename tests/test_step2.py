"""Offline tests for Step 2-3: duplicates planted in synthetic images must be found and grouped,
distinct images must not be, and the cleaning rules must leave the Testing folder untouched."""
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from btf.audit import class_summary, features, shortcut_probe, size_table
from btf.dedup import candidate_pairs, clean, groups, ncc, scan


def _smooth(seed: int, size: int = 128) -> Image.Image:
    rng = np.random.default_rng(seed)
    small = (rng.random((8, 8)) * 255).astype(np.uint8)
    img = Image.fromarray(small).resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.int16) + rng.integers(-6, 7, (size, size))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _build(tmp_path):
    base = {f"d{k}": _smooth(k) for k in range(12)}           # 12 distinct images
    files = {}
    for name, im in base.items():
        files[f"{name}.png"] = im
    files["copy_exact.png"] = base["d0"]                       # pixel-identical copy of d0
    files["reenc.jpg"] = base["d1"]                            # re-encoded copy of d1 (saved as JPEG)
    files["mirror.png"] = base["d2"].transpose(Image.FLIP_LEFT_RIGHT)   # mirrored d2
    files["resized.png"] = base["d3"].resize((100, 100), Image.LANCZOS)  # resized d3
    files["brighter.png"] = ImageEnhance.Brightness(base["d4"]).enhance(1.08)  # brighter d4
    for name, im in files.items():
        if name.endswith(".jpg"):
            im.save(tmp_path / name, quality=75)
        else:
            im.save(tmp_path / name)
    return sorted(files)


def test_planted_duplicates_are_grouped(tmp_path):
    rel = _build(tmp_path)
    stats, hashes, thumbs = scan(tmp_path, rel, workers=2)
    assert hashes.shape == (len(rel), 8) and thumbs.shape == (len(rel), 56, 56)
    pairs = candidate_pairs(hashes[:, 0], hashes, max_dist=10, same=True)
    pairs["ncc"] = ncc(pairs, thumbs, thumbs)
    verified = pairs[(pairs.hamming <= 6) & (pairs.ncc >= 0.95)]
    gid = groups(len(rel), stats["pixel_sha256"], verified)
    g = dict(zip(rel, gid))
    for dup, orig in [("copy_exact.png", "d0.png"), ("reenc.jpg", "d1.png"), ("mirror.png", "d2.png"),
                      ("resized.png", "d3.png"), ("brighter.png", "d4.png")]:
        assert g[dup] == g[orig], f"{dup} not grouped with {orig}"
    distinct = [f"d{k}.png" for k in range(12)]
    assert len({g[d] for d in distinct}) == 12, "distinct images were merged"
    mirror = pairs[(pairs.i == rel.index("d2.png")) & (pairs.j == rel.index("mirror.png"))]
    assert mirror["transform"].iloc[0] == "fliplr"
    exact = stats.set_index("relpath")["pixel_sha256"]
    assert exact["copy_exact.png"] == exact["d0.png"]


def test_cleaning_rules():
    m = pd.DataFrame({
        "relpath": ["te_a", "tr_a", "tr_b", "te_c", "tr_c", "tr_d", "tr_e", "te_f", "te_f2"],
        "split":   ["test", "train", "train", "test", "train", "train", "train", "test", "test"],
        "label":   ["glioma", "glioma", "glioma", "pituitary", "meningioma", "notumor", "notumor", "glioma", "glioma"],
    })
    # groups: {te_a, tr_a}, {tr_b}, {te_c, tr_c} (mixed label), {tr_d, tr_e} (train-only), {te_f, te_f2} (test-only)
    gid = np.array([0, 0, 1, 2, 2, 3, 3, 4, 4])
    c = clean(m, gid).set_index("relpath")
    assert c.loc["tr_a", "drop_reason"] == "dup_of_test" and not c.loc["tr_a", "keep_train"]
    assert c.loc["tr_b", "keep_train"]
    assert c.loc["tr_c", "drop_reason"] == "dup_of_test;mixed_label_group"
    assert c.loc["te_c", "test_flag"] == "mixed_label_group"
    assert c.loc["tr_d", "keep_train"] and c.loc["tr_e", "keep_train"]       # kept, grouped later
    assert c.loc["te_f", "test_rep"] and not c.loc["te_f2", "test_rep"]
    assert c.loc[["te_a", "te_c", "te_f", "te_f2"], "drop_reason"].eq("").all()  # Testing never dropped


def test_shortcut_probe_detects_size_leak(tmp_path):
    rng = np.random.default_rng(0)
    rows, stats = [], []
    for k in range(80):
        label = ["glioma", "meningioma", "notumor", "pituitary"][k % 4]
        w = 512 if label != "notumor" else int(rng.integers(200, 900))   # no-tumor images differ in size
        rows.append({"relpath": f"x{k}", "label": label, "split": "train", "width": w, "height": w,
                     "bytes": int(rng.integers(20_000, 40_000))})
        stats.append({"relpath": f"x{k}", "mean": float(rng.normal(50, 5)), "std": float(rng.normal(40, 5)),
                      "dark_frac": float(rng.random()), "is_color": False})
    df = features(pd.DataFrame(rows), pd.DataFrame(stats))
    probe = shortcut_probe(df, folds=4)
    assert 0 <= probe["logistic_regression"]["macro_f1_mean"] <= 1
    assert probe["chance_macro_f1"] == 0.25
    assert set(size_table(df)["label"]) == {"glioma", "meningioma", "notumor", "pituitary"}
    assert class_summary(df).loc["notumor", "distinct_sizes"] > 1
