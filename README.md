# safura-research

Code for Safura Ali's study (BSc Hons. with Research, AMU; supervisor Prof. Dr. Tamanna Siddiqui):
attention-guided gated fusion of MobileNetV3-Large and EfficientNetV2-B3 for four-class brain
tumor MRI (glioma, meningioma, pituitary, no tumor).

- **Research protocol** (full method, hypotheses, statistics): [`docs/PROTOCOL_v0.1.md`](docs/PROTOCOL_v0.1.md)
- **Plan** (datasets and the 14 steps): [`docs/PLAN.md`](docs/PLAN.md)
- **Decisions log and frozen artefacts:** [`protocol/PROTOCOL.md`](protocol/PROTOCOL.md); deviations: [`protocol/DEVIATIONS.md`](protocol/DEVIATIONS.md)

## Run in Colab
Open a notebook straight from this repo, then run all cells. Each notebook mounts Google Drive
(`MyDrive/btf_work/`), clones this repo and installs what it needs.

| Step | Notebook |
| --- | --- |
| 1 · Setup and download | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/00_setup_download.ipynb) |
| 2–3 · Audit and duplicates | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/01_audit_dedup.ipynb) |
| 2–3 · Duplicate diagnostics (one-off, run 10 Dec; not needed again) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/01b_dedup_diagnostics.ipynb) |
| 4 · Link to Figshare (patients, masks) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/02_figshare_link.ipynb) |
| 5 · Splits and external screen | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/03_splits_external.ipynb) |
| 5b · Second copy detector, new external candidate (GPU) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/03b_copy_detector_external.ipynb) |
| 5c · Final split (split_v3) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/03c_final_split.ipynb) |
| 6–7 · Preprocessing, models, pilot (GPU) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/04_build_pilot.ipynb) |
| 5d · Repaired head crop: re-check copies and units, rebuild training images (GPU) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/03d_fix_headcrop.ipynb) |
| 5e · Add the sister study's copy groups to the split (CPU) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/03e_join_sister_units.ipynb) |
| 8 · Tune the recipe on L1 (GPU, 3–4 h, resumable) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/05_tune.ipynb) |
| 9 · Train all models: 6 variants × 5 seeds + L1/L4 × 5 CV folds (GPU, several sessions) | [Open in Colab](https://colab.research.google.com/github/aahadit/safura-research/blob/main/notebooks/06_train.ipynb) |

If GitHub is unreachable from Colab, upload this repo as `safura-research.zip` to
`MyDrive/btf_work/code/` and set `CODE_SOURCE = "drive_zip"` in the notebook.

## Layout
```text
configs/data_sources.yaml   pinned dataset versions, checksums and expected counts
src/btf/                    all logic; notebooks only call it
  paths.py                  Drive and local folder layout
  env.py                    environment record and lock
  download.py               verified downloads, safe unzip, deterministic zip
  inventory.py              per-image manifest and count checks
  datasets.py               Step 1: fetch, verify, inventory, record versions
  dedup.py                  Steps 2-3: pixel digests, pHash (8 flips/rotations), NCC, groups, cleaning
  audit.py                  Step 2: per-class image statistics and the metadata shortcut probe
  preprocess.py             head crop (Otsu head mask, margin, centred square)
  sheets.py                 image sheets of duplicate pairs for checking by eye
  figshare.py               Figshare .mat reader, Kaggle-to-slice links, patient units
  splits.py                 unit-level stratified split and CV folds
  screen.py                 external screen against Kaggle and within a set
  sscd.py                   SSCD copy-detection descriptors and similarity
  data.py                   224 x 224 preprocessing cache and tf.data input pipeline with augmentation
  models.py                 the ablation ladder L0-L4 (custom SE and gate layers)
  train.py                  two-stage training recipe; resumable runner, one process per run
  run_one.py                trains one run (called by the runner)
  headcrop.py               head crop version 2 (from notebook 03d on; ported from aahadit/ahad-research)
scripts/count_params.py     parameter counts of the L0-L4 ladder
tests/                      offline tests (pytest)
notebooks/                  one notebook per step (00, 01 so far)
protocol/                   PROTOCOL.md (decisions, frozen artefacts), DEVIATIONS.md
docs/                       snapshots of the research protocol and the plan
```

Google Drive (`MyDrive/btf_work/`) holds `data/raw` (downloads, never modified),
`data/manifests`, `protocol/env_lock.json`, and later `runs/`, `preds/`, `results/` and `logs/`.

## Run the tests locally
```bash
pip install -e . pytest pyyaml pandas pillow requests
pytest -q
```
