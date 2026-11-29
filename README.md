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
scripts/count_params.py     parameter counts of the L0-L4 ladder
tests/                      offline tests (pytest)
notebooks/                  one notebook per step (00 so far)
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
