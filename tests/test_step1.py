"""Offline tests for Step 1: synthetic datasets laid out like the real ones."""
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from btf.datasets import fetch, write_versions
from btf.download import ChecksumError, deterministic_zip, safe_extract, verify
from btf.hashing import file_digest
from btf.inventory import check_counts, inventory, label_of, split_of
from btf.paths import Layout

LABEL_DIRS = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No Tumor", "pituitary": "Pituitary"}


def _img(path: Path, size=(64, 48), value=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=value).save(path)


def _zip_dir(src: Path, out: Path) -> Path:
    with zipfile.ZipFile(out, "w") as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(src).as_posix())
    return out


def test_folder_parsing():
    assert label_of("notumor") == label_of("No Tumor") == label_of("no_tumor") == "notumor"
    assert label_of("Glioma") == label_of("glioma_tumor") == "glioma"
    assert label_of("Meningioma") == "meningioma" and label_of("pituitary") == "pituitary"
    assert label_of("Brain_Tumor_MRI_Dataset_Final") is None and label_of("Raw Data") is None
    assert split_of("Training") == "train" and split_of("Testing") == "test" and split_of("val") == "val"
    assert split_of("Raw Data") is None


def test_inventory_counts_and_unlabeled(tmp_path):
    for i in range(3):
        _img(tmp_path / "Training" / "glioma" / f"Tr-gl_{i}.jpg", value=i)
    _img(tmp_path / "Testing" / "notumor" / "Te-no_0.jpg")
    (tmp_path / "__MACOSX").mkdir()
    _img(tmp_path / "__MACOSX" / "Training" / "glioma" / "._x.jpg")
    df = inventory(tmp_path, "k")
    assert len(df) == 4 and set(df.split) == {"train", "test"}
    assert check_counts(df, {"train": {"glioma": 3}, "test": {"notumor": 1}}) == []
    assert check_counts(df, {"train": {"glioma": 4}, "test": {"notumor": 1}}) == ["train/glioma: found 3, expected 4"]
    _img(tmp_path / "Training" / "mystery" / "x.jpg")
    with pytest.raises(ValueError, match="no single class folder"):
        inventory(tmp_path, "k")


def test_safe_extract_refuses_traversal(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="Unsafe path"):
        safe_extract(bad, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_deterministic_zip_and_verify(tmp_path):
    src = tmp_path / "src"
    _img(src / "a" / "1.png")
    _img(src / "b" / "2.png", value=9)
    z1 = deterministic_zip(src, tmp_path / "z1.zip")
    z2 = deterministic_zip(src, tmp_path / "z2.zip")
    assert file_digest(z1) == file_digest(z2)
    verify(z1, bytes=z1.stat().st_size, sha256=file_digest(z1), md5=file_digest(z1, "md5"))
    with pytest.raises(ChecksumError):
        verify(z1, sha256="0" * 64)


def test_ignore_list_and_skipped_report(tmp_path):
    _img(tmp_path / "train" / "Glioma" / "0.jpg")
    _img(tmp_path / "train" / "Glioma" / "1.jfif")
    _img(tmp_path / "model_benchmark.png")
    (tmp_path / "train" / "Glioma" / "2.avif").write_bytes(b"x")
    (tmp_path / "README.txt").write_text("readme")
    df = inventory(tmp_path, "d", ignore=["model_benchmark.png"])
    assert len(df) == 2                                   # .jpg and .jfif counted
    assert df.attrs["ignored"] == ["model_benchmark.png"]
    assert df.attrs["skipped"] == {".avif": 1, ".txt": 1}


def test_external_with_unknown_layout_warns(tmp_path):
    layout = Layout(work=tmp_path / "drive", local=tmp_path / "local")
    layout.create()
    src = tmp_path / "odd"
    _img(src / "Class_A" / "0.jpg")
    z = _zip_dir(src, tmp_path / "odd.zip")
    dst = layout.raw / "pmram_raw" / "PMRAM_Raw_Data.zip"
    dst.parent.mkdir(parents=True)
    dst.write_bytes(z.read_bytes())
    cfg = {"role": "external", "host": "mendeley", "dataset_version": 1,
           "files": [{"name": dst.name, "url": "http://invalid.example", "bytes": z.stat().st_size, "sha256": file_digest(z)}],
           "expected_counts": {"all": {"glioma": 1}}}
    df, rec = fetch("pmram_raw", cfg, layout)
    assert df.empty and rec["status"] == "WARN" and "no single class folder" in rec["problems"][0]


def test_end_to_end_offline(tmp_path):
    """Pre-placed archives with correct checksums: every fetch must reuse them, never the network."""
    layout = Layout(work=tmp_path / "drive", local=tmp_path / "local")
    layout.create()
    stage = tmp_path / "stage"

    # Kaggle: archive already on Drive, so kagglehub is never called
    kg = stage / "kaggle"
    for split, n in (("Training", 2), ("Testing", 1)):
        for lab in ("glioma", "meningioma", "notumor", "pituitary"):
            for i in range(n):
                _img(kg / split / lab / f"{split[:2]}-{lab[:2]}_{i}.jpg", value=i)
    deterministic_zip(kg, layout.raw / "kaggle_v1.zip")
    kcfg = {"role": "dev", "host": "kaggle", "handle": "x/y", "version": 1, "archive": "kaggle_v1.zip",
            "expected_counts": {"train": {l: 2 for l in LABEL_DIRS}, "test": {l: 1 for l in LABEL_DIRS}}}

    # Figshare: .mat files in a zip
    fs = stage / "fs"
    for i in (1, 2, 3):
        (fs / f"{i}.mat").parent.mkdir(parents=True, exist_ok=True)
        (fs / f"{i}.mat").write_bytes(b"MATLAB" + bytes([i]))
    fz = _zip_dir(fs, stage / "brainTumorDataPublic_1-3.zip")

    # PMRAM-like: 'Raw Data/<Class>/...', no split folders
    pm = stage / "pm"
    for lab, d in LABEL_DIRS.items():
        for i in range(2):
            _img(pm / "Raw Data" / d / f"{i}.jpg", value=i)
    pz = _zip_dir(pm, stage / "pm.zip")

    # BDNeuro-like: '<Top>/train|val|test/<Class>/...'
    bd = stage / "bd"
    for split, n in (("train", 2), ("val", 1), ("test", 1)):
        for lab, d in LABEL_DIRS.items():
            for i in range(n):
                _img(bd / "Brain_Tumor_MRI_Dataset_Final" / split / d / f"{i}.jpg", value=i)
    bz = _zip_dir(bd, stage / "bd.zip")

    def place(name, fname, src):
        dst = layout.raw / name / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        return {"name": fname, "url": "http://invalid.example/never-used", "bytes": src.stat().st_size,
                "sha256": file_digest(src)}

    fcfg = {"role": "helper", "host": "figshare", "article_version": 8,
            "files": [place("figshare_cheng", fz.name, fz)], "expected_mat_files": 3}
    pcfg = {"role": "external", "host": "mendeley", "dataset_version": 1,
            "files": [place("pmram_raw", "PMRAM_Raw_Data.zip", pz)],
            "expected_counts": {"all": {l: 2 for l in LABEL_DIRS}}}
    bcfg = {"role": "external", "host": "mendeley", "dataset_version": 8,
            "files": [place("bdneuro_v8", "BDNeuro_v8.zip", bz)],
            "expected_split_totals": {"train": 8, "val": 4, "test": 5}, "expected_total": 16}

    recs = []
    for name, cfg in (("kaggle_nickparvar", kcfg), ("figshare_cheng", fcfg), ("pmram_raw", pcfg), ("bdneuro_v8", bcfg)):
        _, rec = fetch(name, cfg, layout)
        recs.append(rec)
    status = {r["dataset"]: r["status"] for r in recs}
    assert status == {"kaggle_nickparvar": "PASS", "figshare_cheng": "PASS", "pmram_raw": "PASS", "bdneuro_v8": "WARN"}
    assert recs[0]["counts"]["train"]["total"] == 8
    src_cfg = tmp_path / "sources.yaml"
    src_cfg.write_text("x: 1\n")
    out = write_versions(recs, layout, src_cfg)
    payload = json.loads(out.read_text())
    assert len(payload["manifest_sha256"]) == 4
    # Re-running must be a no-op that gives the same manifests
    before = payload["manifest_sha256"]
    for name, cfg in (("kaggle_nickparvar", kcfg), ("figshare_cheng", fcfg), ("pmram_raw", pcfg), ("bdneuro_v8", bcfg)):
        fetch(name, cfg, layout)
    after = json.loads(write_versions(recs, layout, src_cfg).read_text())["manifest_sha256"]
    assert before == after


def test_adopt_upload_plain_and_wrapped(tmp_path):
    import hashlib, io, zipfile
    import pytest
    from btf.download import ChecksumError, adopt_upload
    payload = b"zip-bytes-of-the-dataset" * 10
    sha = hashlib.sha256(payload).hexdigest()
    p = adopt_upload(payload, tmp_path / "a" / "data.zip", bytes=len(payload), sha256=sha, inner_suffix="Data Set.zip")
    assert p.read_bytes() == payload
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("82mtzd8x72-3/Data Set.zip", payload)
    q = adopt_upload(buf.getvalue(), tmp_path / "b" / "data.zip", bytes=len(payload), sha256=sha, inner_suffix="Data Set.zip")
    assert q.read_bytes() == payload
    with pytest.raises(ChecksumError):
        adopt_upload(b"other", tmp_path / "c" / "data.zip", bytes=len(payload), sha256=sha)
