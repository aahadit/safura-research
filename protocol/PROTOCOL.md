# Research protocol

Status: **v0.1 draft**. It becomes v1.0 when Prof. Dr. Tamanna Siddiqui signs off the
changes from the 7th-semester report; tag that commit `protocol-v1.0`.

Full protocol: `docs/PROTOCOL_v0.1.md` (live Claude Doc: https://claude.ai/artifact/5SeeZi8cVYWdpVFfWviizy)
Short plan (datasets and 14 steps): `docs/PLAN.md` (live Claude Doc: https://claude.ai/artifact/MmjKDjbkLCrTMHKMw4aDti)

## Decisions log
| Date | Decision | Basis |
| --- | --- | --- |
| 2026-11-25 | Framework: TensorFlow / Keras (Colab's preinstalled versions, locked in `env_lock.json`) | Recommended default; both backbones in `keras.applications`; matches the review's 15.9M parameter count |
| 2026-11-25 | Kaggle dataset pinned to version 1 (2021-09-24, 7,023 images). Version 2 (2026-02-13) is not used | Kaggle API version list; version 1 is the release the report and the literature use |
| 2026-11-29 | Code repository: public GitHub repo `aahadit/safura-research`; no data or results are committed | Lets Colab clone without a token |
| 2026-11-25 | External candidates: PMRAM "Raw Data.zip" (primary), BDNeuro-MRI v8 (backup). PMRAM's augmented archive is never downloaded | Protocol, Data section |

## Frozen artefacts (fill in as each gate passes)
Data paths are relative to the Drive folder `MyDrive/btf_work/`; `configs/` is in this repo.

| Gate | Artefact | SHA-256 |
| --- | --- | --- |
| 1 | `data/manifests/data_versions.json` | |
| 1 | `protocol/env_lock.json` | |
| 2 | `data/manifests/split_v1.csv` | |
| 2 | `data/manifests/folds_v1.csv` | |
| 3 | `configs/base.yaml` (recipe after tuning) | |
