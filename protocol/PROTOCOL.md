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
| 2026-12-10 | Notebook 01 final run (STEP 2-3 CHECK: PASS): 23,911 copy pairs; 1,845 groups of 2+ images (largest 81); 1,045 of 1,311 test images (79.7%) have a copy in Training, in 944 distinct test groups. Under the protocol split, 3,551 training images are kept (2,320 groups): glioma 1,182, meningioma 1,017, no tumor 292, pituitary 1,060. Largest/smallest class 4.05 > 1.5, so class weights apply as written. 4 mixed-label groups (meningioma/pituitary) | Notebook 01, commit 1ccfd23 |
| 2026-12-10 | Planned for notebook 03: a training image is also dropped when any test image scores rank ≥ 0.85 with it (a guard band below the 0.90 copy threshold), because all 8 inspected pairs at 0.85–0.90 that were not joined looked like copies. Groups for the train/validation split stay at 0.90 | Notebook 01 sheet `sheet_not_joined_085.jpg` |
| 2026-12-10 | Notebook 02 (STEP 4 CHECK: PASS): every Figshare patient (233) and 3,063 of 3,064 slices are found in Kaggle. Linked: glioma 1,621 of 1,621, pituitary 1,742 of 1,757, meningioma 1,387 of 1,645 (the rest are SARTAJ images); no-tumor 0. 783 of the 788 linked test images have their patient among the kept training images (206 of 210 test patients); only 5 test images are patient-clean. 4 Kaggle pituitary images are meningioma in Figshare (patients 101127, 102985). Copy groups joined by patient: 3,267 groups → 672 units (glioma 87, meningioma 204, no tumor 305, pituitary 78) | Notebook 02, commit 3d3d3c9 |
| 2026-12-10 | **Split design changed** (replaces protocol v0.1 point 2 and Data step 5's "Testing folder kept"): the official Testing folder is not used, because its tumor images share patients with Training. All 7,023 images are pooled and split by unit (copy group + Figshare patient + guard band rank ≥ 0.85), class by class: 20% test, then 15% of the rest validation, seed 2026; 5 CV folds over train + validation by unit. Units with two labels and images whose label differs from Figshare are excluded. The guard band now joins units instead of dropping training images. Results cannot be compared directly with papers using the official folder; the paper says why | Ahad's decision, 10 Dec 2026; supervisor to confirm |
| 2026-12-10 | Notebook 03 (split part as planned): units 672 → 671 after the guard band; 27 images excluded (2 patient units with two labels: 101127, 102985). split_v1: test 20.0% and validation 15.0% of the rest in every class; test units glioma 17, meningioma 35, no tumor 55, pituitary 13; training class ratio 1.23, so no class weights | Notebook 03, commit ac86094 |
| 2026-12-10 | **External screen failed.** PMRAM: images that copy Kaggle (copy rule or rank ≥ 0.85) glioma 92%, meningioma 69%, no tumor 73%, pituitary 100%; survivors 193 (pituitary 0). BDNeuro-MRI v8 (described by its authors as Bangladeshi clinical data): 80–89% per class; survivors 791 (no tumor 89). Neither keeps 100 per class. The surviving images closest to Kaggle (rank 0.72–0.85) were, by eye, also copies (rotated, blurred, noised), so notebook 01's rule under-detects heavily edited copies | Notebook 03 sheets |
| 2026-12-10 | Response (Ahad's choice): add a second copy detector, SSCD (Pizzi et al., CVPR 2022; model sscd_disc_mixup), with its threshold set on our data as the 99.9th percentile of the best similarity between different Figshare patients; re-check the internal split with it (split_v2) and re-screen all external candidates, adding Mendeley 82mtzd8x72 v3 (1,200 images, CC BY 4.0, source not named; pinned in configs/data_sources_ext2.yaml). If no set keeps 100 images per class, H3 is dropped and the screening result is reported | Notebook 03b |
| 2026-11-29 | Code repository: public GitHub repo `aahadit/safura-research`; no data or results are committed | Lets Colab clone without a token |
| 2026-11-25 | External candidates: PMRAM "Raw Data.zip" (primary), BDNeuro-MRI v8 (backup). PMRAM's augmented archive is never downloaded | Protocol, Data section |

## Frozen artefacts (fill in as each gate passes)
Data paths are relative to the Drive folder `MyDrive/btf_work/`; `configs/` is in this repo.

| Gate | Artefact | SHA-256 |
| --- | --- | --- |
| 1 | `data/manifests/data_versions.json` (run 2 Dec 2026, code 85b1eee) | `c0a3b03779b25177eb2e5e4c37c7133c975c6bdd1dfbda22317a7d71deef43fd` |
| 1 | `protocol/env_lock.json` (TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6) | `a042b398179e6f5b3297c1efbd2a18385f3eab7af9d405ce944e5f6e7cca0a34` |
| 2 | `data/manifests/kaggle_clean_v1.csv` (notebook 01, run 10 Dec 2026, code 2c02f00) | `dbc949dd735ee489a0b8c38ecfaa6c5d42bb00dc7543fe7c07421237b49dcd43` |
| 2 | `data/manifests/step2_summary.json` (same run) | `d9d5fd3b4d659d0b98713354c2e7ad0a1b6cdb962272991296a50133ab38e21d` |
| 2 | `data/manifests/kaggle_units_v1.csv` (notebook 02, run 10 Dec 2026, code 36540a5) | `3e2858d7348f87f9d1a26c1e97eebedfa5271daf18f54893be573e4b9932b67d` |
| 2 | `data/manifests/kaggle_figshare_links.csv` (same run) | `8fda32511914daa9e8e6a942c257e7cda3f4414ebcb8b3ce5d1ed91a22eaafc7` |
| 2 | `data/manifests/split_v1.csv` | |
| 2 | `data/manifests/folds_v1.csv` | |
| 3 | `configs/base.yaml` (recipe after tuning) | |
