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
| 2026-12-02 | Gate 1 (data part) passed: Kaggle v1 7,023 images (5,712 / 1,311, every class count as in the report); Figshare 3,064 `.mat` files | Notebook 00 output, commit 8fa85e4 |
| 2026-12-02 | PMRAM "Raw Data.zip" holds 1,505 images (glioma 373, meningioma 363, no tumor 396, pituitary 373), not the 1,600 its dataset page states; no files were skipped. Used as found | Notebook 00 skipped-file report |
| 2026-12-02 | BDNeuro-MRI v8 holds 5,941 images (4,160 / 892 / 889) as published; its two author charts and three info files (.csv, .md) are not data | Notebook 00 |
| 2026-12-02 | Metadata alone predicts the class (logistic regression macro-F1 0.712, random forest 0.807; chance 0.25): image size and framing differ by class. Images will be cropped to the head and intensity-normalised per image; the probe is re-run after preprocessing | Notebook 01 shortcut probe |
| 2026-12-10 | Duplicate rule, final: two images are copies if they have the same decoded pixels, **or** whole-image pHash distance ≤ 6 with 56-px thumbnail NCC ≥ 0.95 (protocol rule), **or** head-crop rank correlation ≥ 0.90 under the best of 8 flips/rotations. Copies are grouped by union-find. The 2 Dec note that the protocol rule over-flags was wrong: inspecting 80 pairs across score bands in notebook 01b showed most of its matches are the same slice under rotation, cropping or contrast change. The head-crop rule adds copies the protocol rule misses (240 pairs at rank ≥ 0.98, all copies in the 8 inspected). No score separates copies cleanly from other scans, so the rule leans toward joining: a missed copy leaks into the test, while a false join only costs a training image | Notebook 01b output, commit 71f0b8c |
| 2026-12-10 | The Kaggle Testing folder overlaps Training far more than the literature reports. Direct test–train copies (protocol rule): 1,037 of 1,311 test images (79.1%); every one of the 405 no-tumor test images; 389 of them with no flip or rotation. Even near-identical copies only (head-crop rank ≥ 0.995) cover 637 test images (48.6%). The no-tumor class is one slice repeated many times under augmentation (largest group 81 images, 26 of them in Testing) | Notebook 01b, sections 6 and 11 |
| 2026-12-10 | Seen while inspecting, not yet measured: some images labelled no tumor show a visible lesion (e.g. Te-no_0150, Tr-no_0865, Tr-no_0838); some carry a watermark; 40 Testing images are named `Te-xxTr_*`. Reported as dataset limitations | Notebook 01b image sheets |
| 2026-11-29 | Code repository: public GitHub repo `aahadit/safura-research`; no data or results are committed | Lets Colab clone without a token |
| 2026-11-25 | External candidates: PMRAM "Raw Data.zip" (primary), BDNeuro-MRI v8 (backup). PMRAM's augmented archive is never downloaded | Protocol, Data section |

## Frozen artefacts (fill in as each gate passes)
Data paths are relative to the Drive folder `MyDrive/btf_work/`; `configs/` is in this repo.

| Gate | Artefact | SHA-256 |
| --- | --- | --- |
| 1 | `data/manifests/data_versions.json` (run 2 Dec 2026, code 85b1eee) | `c0a3b03779b25177eb2e5e4c37c7133c975c6bdd1dfbda22317a7d71deef43fd` |
| 1 | `protocol/env_lock.json` (TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6) | `a042b398179e6f5b3297c1efbd2a18385f3eab7af9d405ce944e5f6e7cca0a34` |
| 2 | `data/manifests/split_v1.csv` | |
| 2 | `data/manifests/folds_v1.csv` | |
| 3 | `configs/base.yaml` (recipe after tuning) | |
