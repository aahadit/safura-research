# Research Protocol: Attention-Guided Gated Fusion of MobileNetV3-Large and EfficientNetV2-B3 for Four-Class Brain Tumor MRI

> **Snapshot of the Claude Doc, 29 Nov 2026** ([live version](https://claude.ai/artifact/5SeeZi8cVYWdpVFfWviizy)). Draft v0.1, not yet frozen.
> Settled since this draft (see `protocol/PROTOCOL.md`, decisions log): framework is TensorFlow / Keras;
> Kaggle dataset pinned to version 1 (2021-09-24); the code repo is this public repo `aahadit/safura-research`
> (the draft below still says "private" and `brain-tumor-fusion/`).

Nov 23, 2026 · @Ahad · Draft v0.1 for discussion, not yet frozen

## Purpose and hypotheses

The experiments test one claim fixed before any run: the attention-plus-gate model (L4) beats concatenation with the same parameter count (L1) in macro-F1 on the same test images. Everything else supports that test or answers the report's other two hypotheses. A null result is reportable and is planned for.

| ID | Question | Comparison | Primary evidence |
| --- | --- | --- | --- |
| H1 (primary) | Does image-dependent weighting help at equal capacity? | L4 vs L1 | Paired bootstrap 95% CI of the macro-F1 difference; exact McNemar per seed |
| H2 | Is the fused model worth its cost over one backbone? | L4 vs the best single backbone, chosen on validation | Macro-F1, ECE and Brier differences, read against parameters, FLOPs and latency |
| H3 | Does the gated model generalize better? | Accuracy drop from internal to external test, L4 vs L1 | Bootstrap CI of the difference between the two drops |
| Secondary | Which component helps? | L1 vs L0, L2 vs L1, L3 vs L1, L4 vs L2 and L3, L4 vs soft voting | Same tests, Holm-adjusted |
| Explanations | Can a decision be traced to a branch and to the tumor? | E1–E5 on L4 | Per-branch maps, map–mask overlap, randomization check |

Accuracy alone decides nothing here: on 1,311 test images one image is 0.076 percentage points, and published accuracy on this benchmark already runs from 97.6% to 99.9%.

## Changes from the report

The report's design, backbones, fusion module, metrics and hypotheses stay as written; eleven points of execution change, two of them because the report as written would leak or fail. Each needs the supervisor's agreement before the protocol is frozen.

| # | Report says | Protocol does | Why |
| --- | --- | --- | --- |
| 1 | External test on Figshare or Br35H (2.4.1) | External test on BDNeuro-MRI v8 or PMRAM, after a near-duplicate screen against every Kaggle image | Figshare, SARTAJ and Br35H are already inside the benchmark ([dataset card](https://ieee-dataport.org/documents/brain-tumor-mri-dataset)). One benchmark study found 4,266 of 5,941 BDNeuro images (71.8%) were near-duplicates of Kaggle images ([arXiv 2611.11793](https://arxiv.org/pdf/2611.11793)) |
| 2 | Official folders unchanged, and duplicates removed before partitioning | Testing folder kept as is; every Training image that duplicates a test image is dropped; remaining duplicate groups never straddle train and validation | Resolves the contradiction and keeps the test set comparable with the literature. The same study found 569 of 1,600 test images (35.6%) with a verified near-duplicate in Training |
| 3 | 7,023 images, 5,712 / 1,311 | Download the Kaggle version with exactly those counts; record its version number and file hashes | Recent papers use a 1,600-image test folder (400 per class) under the same dataset name, which suggests a newer release |
| 4 | H1 macro-F1 tested with McNemar | McNemar for correctness, paired bootstrap for macro-F1 | McNemar compares error counts, not F1 |
| 5 | "Comparable" parameter count | L1–L3 heads sized to match L4 within 400 parameters (Models section) | Makes the matched-capacity claim checkable |
| 6 | Best single backbone = EfficientNetV2-B3 (H2) | Best single backbone chosen by validation macro-F1 before the test set is opened | The comparator is checked, not assumed |
| 7 | Resize to 224 × 224 | Crop to the brain, pad to square, then resize (proposed; see Decisions) | Image sizes differ by source and the dataset author advises removing margins; a plain resize can let aspect ratio reveal the source, and so the class |
| 8 | Patient-level split not possible | Recover patient IDs for Figshare-origin tumor images by matching them to Cheng's release; report patient overlap and a patient-clean test subset | Turns an unknown leak into a measured one |
| 9 | ECE and Brier | Same, plus temperature scaling fitted on validation, reported before and after | H2 compares calibration, and a ranking can reverse after scaling |
| 10 | Grad-CAM per backbone, SHAP | Adds explanation checks E1–E5 from the review paper | The study should meet the review's own recommendations |
| 11 | Not stated | Holm correction across the secondary comparisons | Six tests at α = 0.05 would otherwise inflate false positives |

The arXiv benchmark is a preprint. Its numbers are used here only to plan; we measure our own, and it will not be cited in the paper.

## Data

Development uses the pinned 7,023-image Kaggle release. Its test folder is read once, after all training ends, and external data is screened before any model sees it.

| Dataset | Role | Images | Notes |
| --- | --- | --- | --- |
| [Kaggle Brain Tumor MRI (Nickparvar)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) | Development and internal test | 7,023 (5,712 train / 1,311 test) | Merges Figshare, SARTAJ and Br35H; glioma images come from Figshare, no-tumor images from Br35H |
| Cheng et al. Figshare release | Patient IDs and tumor masks for E2 | 3,064 slices, 233 patients | Cannot be a test set: it is inside the benchmark |
| [BDNeuro-MRI v8](https://data.mendeley.com/datasets/zwr4ntf94j) | External candidate A | 5,941 (4,160 / 892 / 889) | Epic & CSCR Hospital, Bangladesh; heavy overlap with Kaggle reported |
| [PMRAM](https://data.mendeley.com/datasets/m7w55sw88b) | External candidate B | 1,600 raw (400 per class) | Bangladeshi hospitals; raw images only, never the 6,000 augmented copies |
| [BRISC 2025](https://zenodo.org/records/17524350) | External candidate C | 6,000 (5,000 / 1,000) | Collated from public datasets, so overlap is expected |

1. **Download and hash.** Fetch the Kaggle version whose counts match the report, record its version number, and write a manifest with path, class, split, source and SHA-256 for every file.
2. **Audit.** Count, size, channels, format and mean intensity per class and split. Shortcut check: a logistic regression on metadata alone (width, height, aspect ratio, file size, mean, SD), 5-fold CV. Macro-F1 well above 0.25 means image format reveals the class.
3. **Exact duplicates.** SHA-256 of the decoded grayscale pixels, so re-encoded copies are caught.
4. **Near-duplicates.** 64-bit pHash, candidates at Hamming distance ≤ 6, verified by normalized cross-correlation ≥ 0.95 on 56 × 56 grayscale thumbnails. We confirm these thresholds by inspecting 50 candidate pairs at distances 4–10 before freezing them.
5. **Groups and cleaning.** Verified pairs form groups. Drop from Training every group that touches a test image. Groups with mixed labels are flagged, kept out of training and reported. Test results are reported on all 1,311 images and on one image per test group.
6. **Validation split.** 15% of cleaned Training, stratified by class and grouped by duplicate group, split seed 2026. One split serves every variant and seed.
7. **CV folds.** 5 stratified, grouped folds over the cleaned Training pool, for the stability check.
8. **Figshare linkage.** Match each Kaggle tumor image to a Figshare slice with the same pHash + NCC rule, and attach its patient ID and mask. Report the match rate per class and split, and the share of test images whose patient also appears in training. If that share is material, add a patient-clean test subset as a sensitivity analysis and use patient IDs as groups in step 6.
9. **External screen.** Screen each candidate against all Kaggle images and within itself. Primary set = images with no verified duplicate; strict set = also no hash candidate. Pick the primary external dataset on these counts alone (most surviving images, every class ≥ 100) before any model runs on it.

**Preprocessing**, identical for every variant and for external data: convert to 3 channels, crop to the brain (Otsu threshold, largest contour, 5-pixel margin), pad to square, resize to 224 × 224 bilinear, cache as uint8. Each backbone's own normalization runs inside the model.

**Augmentation**, training only: rotation ±10°, horizontal flip (p = 0.5), zoom ±10%, shift ±5%, brightness and contrast ±10%. No vertical flip.

## Models and the ablation ladder

All two-backbone variants have 17.34 million trainable parameters, to within 400, so any difference between L1 and L4 comes from the fusion rule, not from size. The backbones are the ImageNet-pretrained Keras MobileNetV3-Large and EfficientNetV2-B3 without their classifier heads: 2,996,352 and 12,930,622 parameters, 15,926,974 together. That matches the review paper's 15.9 million.

The full model, L4, with k ∈ {M, E} for the two backbones:

```latex
h_k = \mathrm{LN}\!\left(W_k\,\mathrm{GAP}(f_k(x)) + b_k\right) \in \mathbb{R}^{512}
\\
s = \sigma\!\left(W_2\,\delta(W_1[h_M; h_E])\right), \qquad [h'_M; h'_E] = s \odot [h_M; h_E]
\\
(w_M, w_E) = \mathrm{softmax}\!\left(W_g[h'_M; h'_E]\right), \qquad z = w_M h'_M + w_E h'_E
\\
p(y \mid x) = \mathrm{softmax}\!\left(W_o\,\mathrm{Dropout}(\delta(W_h z))\right)
```

| Variant | Tests | Fusion (review operator) | Head width H | Trainable parameters |
| --- | --- | --- | --- | --- |
| L0-M | MobileNetV3-Large alone | none | 256 | 3,597,364 |
| L0-E | EfficientNetV2-B3 alone | none | 256 | 13,741,730 |
| SV | Soft voting of L0-M and L0-E, same seed | Mean of probabilities | n/a | 17,339,094 (sum) |
| L1 | Value of a second backbone | Concatenation (1) | 259 | 17,340,897 |
| L2 | Channel attention | SE on the concatenation (2), r = 16 | 131 | 17,341,345 |
| L3 | Branch gate | Softmax gate (4) | 512 | 17,341,140 |
| L4 | Proposed | (2) then (4) | 256 | 17,340,948 |

Counts come from building each variant in Keras 3.15 with untrained weights (script `scripts/count_params.py`); batch-norm statistics, about 134,000 more, are not trainable. Soft voting lands within 2,000 parameters of L4 by coincidence, so it is a fair decision-level comparator too.

- **Projection and LayerNorm in every two-branch variant.** The gate's weights are readable only if both vectors share a scale (review, Section VIII).
- **Gate starts neutral.** Gate weights are initialized to zero, so every image starts at 0.5 / 0.5.
- **No load-balancing loss.** If the gate collapses onto one backbone, that is a finding to report, not a failure to fix.
- **Backbones output feature maps.** Pooling sits in the fusion module, so each backbone's final map (7 × 7 × 960 and 7 × 7 × 1536 at 224 input) is directly the Grad-CAM target for E1.

## Training recipe

One recipe trains every variant. It is tuned on the baseline L1, not on the proposed model, then frozen, so any tuning advantage works against H1.

| Setting | Value |
| --- | --- |
| Framework | TensorFlow / Keras 3, versions pinned in `env.json` (see Decisions) |
| Precision | Mixed float16 on the GPU; final softmax in float32 |
| Input | 224 × 224 × 3, batch 32 |
| Loss | Categorical cross-entropy, no label smoothing (it would distort the calibration comparison) |
| Class weights | Only if the largest-to-smallest class ratio exceeds 1.5 after cleaning; it is 1.21 before |
| Stage 1 | Backbones frozen; fusion and head trained 5 epochs, Adam, learning rate 1e-3 |
| Stage 2 | All backbone layers unfrozen, batch norm kept in inference mode; Adam with cosine decay from the tuned rate, up to 40 epochs |
| Model selection | Checkpoint with the lowest validation loss; early stopping after 8 epochs without improvement |
| Tuning grid (L1 only, seed 0) | Stage-2 learning rate {3e-5, 1e-4, 3e-4} × dropout {0.2, 0.4}: 6 runs, chosen on validation macro-F1 |
| Seeds | 0–4; each sets new-layer initialization, data order and augmentation. The split stays fixed |
| Determinism | `keras.utils.set_random_seed` and TensorFlow op determinism; the GPU model is logged, since some GPU kernels still vary |
| Logged per run | Config snapshot, git commit, per-epoch history, seconds per epoch, best checkpoint |

The test folder is not read during training. Each run saves its checkpoint only, and test predictions are produced once, in Step 7.

## Run matrix and compute budget

The study needs 47 training runs; everything after training reads saved predictions and needs no retraining.

| Block | Variants | Seeds or folds | Training runs |
| --- | --- | --- | --- |
| Pilot (timing and checks) | L4 | 1 seed, 3 epochs | 1 |
| Tuning | L1 | 6 settings, seed 0 | 6 |
| Main | L0-M, L0-E, L1, L2, L3, L4 | 5 seeds | 30 |
| Cross-validation | L1, L4 | 5 folds, seed 0 | 10 |
| Soft voting, external test, explanations | Reuse main models | none | 0 |

**Budget estimate, to be replaced after the pilot.** If an epoch of a two-backbone model takes about 40 s on a T4 with cached uint8 images, a 45-epoch run is about 30 min, and the 47 runs need roughly 20–25 GPU-hours. Single-backbone runs are faster.

Colab's free tier caps a session at 12 hours, with a 90-minute idle disconnect and no guaranteed GPU; Pro costs $9.99 a month for 100 compute units ([Thunder Compute](https://www.thundercompute.com/blog/google-colab-alternatives)). Kaggle Notebooks give about 30 free GPU-hours a week as a fallback. Either way the runner must resume: a checkpoint goes to Drive every epoch, and a finished run writes a `DONE` marker that the runner skips.

## Statistical analysis plan

H1 is decided by one pre-set rule on one number, the seed-averaged macro-F1 difference L4 − L1, and the rule allows three outcomes: supported, equivalent or inconclusive.

**Metrics reported for every variant**, as mean ± SD over 5 seeds with per-seed values: accuracy; macro precision, recall and F1; per-class precision, recall, specificity and F1; multiclass MCC; one-vs-rest macro ROC-AUC; confusion matrix; Brier score; ECE (15 equal-width bins, top label).

| Hypothesis | Statistic | Test | Supported when |
| --- | --- | --- | --- |
| H1 | Δ macro-F1 (L4 − L1), averaged over seeds | Paired bootstrap over test images, 10,000 resamples, the same resample for both models and all seeds; exact two-sided McNemar per seed | CI lower bound > 0 **and** McNemar p < 0.05 in at least 3 of 5 seeds |
| H1, null side | Same Δ | Same CI | Practically equivalent if the whole CI lies within ±0.5 points; otherwise inconclusive |
| H2 | Δ macro-F1, Δ ECE, Δ Brier (L4 vs best L0) | Paired bootstrap; Holm across the three | Any adjusted CI favours L4; cost is reported beside it either way |
| H3 | Drop(L1) − Drop(L4), where drop = internal − external accuracy | Internal and external sets bootstrapped independently; McNemar L4 vs L1 on the external set | CI lower bound > 0 |
| Secondary | L1 vs best L0, L2 vs L1, L3 vs L1, L4 vs L2, L4 vs L3, L4 vs SV | Bootstrap CI and McNemar, Holm-adjusted across the six | Adjusted p < 0.05 |

**Why a null is likely, and still useful.** At 99% accuracy the test set holds about 13 errors. An exact two-sided McNemar needs 6 discordant images all in one direction to reach p = 0.031; with 5 the smallest p is 0.0625. The ±0.5-point equivalence margin, about 6–7 images, lets a null be read as "no practical difference" rather than "underpowered". The margin and the 3-of-5 rule are proposals to confirm.

Cross-validation results (L1 and L4, 5 folds) are reported for stability only and do not enter the H1 decision. Other papers' accuracies are never ranked against ours: only methods re-run under this protocol are compared.

## Calibration and computational cost

Every variant is measured by one script under one set of conditions, so the cost and calibration columns can be compared row by row.

**Calibration.** ECE (15 bins), Brier score and a reliability diagram per variant. Temperature scaling is then fitted per model on the validation set (one scalar, minimizing negative log-likelihood) and applied to the test set; both sets of figures are reported. Soft voting averages the probabilities first, then is calibrated as one model.

| Cost measure | How it is measured |
| --- | --- |
| Parameters | Total and trainable, from the built model |
| FLOPs | TensorFlow profiler on the frozen graph, 224 × 224, batch 1; reported as MACs and as FLOPs = 2 × MACs, with the convention named |
| Latency | T4 GPU and Colab CPU, batch 1 and batch 32; 50 warm-up and 300 timed passes; median and interquartile range; precision stated |
| Memory and size | Peak GPU memory during inference; size of the saved model on disk |

Soft voting's cost is the sum of its two models. "Lightweight" appears in the paper only with these numbers beside it.

## Explainability checks

The five checks from the review paper are run on L4 (seed 0, plus all seeds where cheap). Each one gives a number, not only a picture.

| Check | What is done | Reported |
| --- | --- | --- |
| E1 Per-branch maps | Grad-CAM and Grad-CAM++ on each backbone's final feature map, for the predicted class; one map per branch per image | Target layer named for each branch; paired maps for sample images |
| E2 Map–mask overlap | On Figshare-matched test images (tumor classes): share of map energy inside the tumor mask, and Dice at the top-20% threshold | Per branch and per class, with the number of matched images |
| E3 Randomization sanity check | Cascade-randomize the top blocks of each backbone and recompute the maps | Rank correlation and SSIM between original and randomized maps; a map that barely changes fails |
| E4 Gate against maps | For each image, compare the gate weight wₑ with which branch's map holds more energy inside the mask | Spearman ρ; gate-weight histogram per class; share of images with one weight > 0.95 (collapse) |
| E5 Errors shown | Maps for misclassified images beside correct ones | Every L4 seed-0 error in an appendix grid |

**SHAP**, two levels. Image level: GradientExplainer on 100 test images stratified by class, with 100 training images as background. Branch level: SHAP on the 1,024-value attended vector \[h′ₘ; h′ₑ\] that feeds the gate and head, summed per branch and set against the gate weights; this is the only SHAP view that says which backbone mattered (review, Section VIII).

All maps are described as evidence of model behavior, not of clinical correctness.

## Colab setup and file structure

Code lives in a private GitHub repository, and data and outputs live on Google Drive. Each notebook mounts Drive, checks out a tagged commit, installs pinned requirements and copies the image cache to the Colab disk, because reading from Drive during training is slow.

```text
brain-tumor-fusion/                  GitHub repo, cloned into /content each session
├── README.md
├── requirements.txt                 exact versions
├── protocol/
│   ├── PROTOCOL.md                  this document, frozen as v1.0
│   └── DEVIATIONS.md                every later change, dated, with its reason
├── configs/
│   ├── base.yaml                    shared recipe, frozen after tuning
│   └── L0_mnv3.yaml  L0_effv2.yaml  L1.yaml  L2.yaml  L3.yaml  L4.yaml
├── src/btf/                         importable package; notebooks only call it
│   ├── data.py                      manifests, crop, cache, tf.data pipeline
│   ├── dedup.py                     SHA-256, pHash, NCC, groups
│   ├── splits.py                    grouped stratified split and folds
│   ├── models.py                    backbones, operators (1)–(4), head, ladder
│   ├── train.py                     two-stage training, resumable runner
│   ├── evaluate.py                  metrics, ECE, Brier, temperature scaling
│   ├── stats.py                     bootstrap, exact McNemar, Holm
│   ├── cost.py                      parameters, FLOPs, latency, memory
│   └── xai.py                       Grad-CAM(++), SHAP, E1–E5
├── scripts/count_params.py          parameter table of the Models section
├── tests/                           shape, parameter-count and gate-sum checks
└── notebooks/
    ├── 00_setup_download.ipynb
    ├── 01_audit_dedup.ipynb
    ├── 02_figshare_link.ipynb
    ├── 03_splits_external_screen.ipynb
    ├── 04_build_pilot.ipynb
    ├── 05_tune_L1.ipynb
    ├── 06_train_runner.ipynb
    ├── 07_evaluate_stats.ipynb
    ├── 08_calibration_cost.ipynb
    ├── 09_xai.ipynb
    ├── 10_external_test.ipynb
    └── 11_figures_tables.ipynb

MyDrive/btf_work/                    Google Drive, persists between sessions
├── data/
│   ├── raw/                         downloads, never modified
│   ├── manifests/                   all.csv, dedup_groups.csv, split_v1.csv, folds_v1.csv, external_*.csv
│   └── cache/                       224 × 224 uint8 arrays (.npy)
├── runs/<variant>/seed<k>/          config.yaml, env.json, history.csv, best.keras, DONE
├── preds/<variant>/seed<k>/         test_probs.npz, external_probs.npz (written once, Step 7)
├── results/                         tables (.csv), figures (.pdf), stats.json
└── logs/
```

- **Notebooks stay thin.** Logic lives in `src/btf`, so every notebook runs the same tested code.
- **A run is named by variant and seed**, reads one YAML config and writes only into its own folder.
- **Manifests are versioned** (`split_v1.csv`) and their SHA-256 is recorded in `PROTOCOL.md`; a new split means a new version, never an edit.
- **Raw data is read-only**; caches can always be rebuilt from raw data and the manifests.
- **Statistics read saved predictions**, so analyses can be rerun without retraining.

## Stepwise execution order

The work runs in six phases separated by five gates, and no phase starts until the gate before it is met. The highlighted gate is the one that protects the result: the test folder stays unread until every training run is finished.

```mermaid
flowchart TD
  A["1 · Set up<br/>notebook 00"] -->|"Gate: protocol v1.0 signed; downloads match 7,023 images"| B["2 · Data<br/>notebooks 01–03"]
  B -->|"Gate: manifests frozen and hashed; external set chosen"| C["3 · Build and tune<br/>notebooks 04–05"]
  C -->|"Gate: recipe frozen in base.yaml; unit tests pass"| D["4 · Train<br/>notebook 06"]
  D ==>|"Gate: all 40 runs done; test folder still unread"| E["5 · Analyse<br/>notebooks 07–10"]
  E -->|"Gate: all pre-specified analyses done; deviations logged"| F["6 · Write up<br/>notebook 11"]
```

Any change made after a gate goes into `DEVIATIONS.md` with its date and reason, and is reported in the paper.

## Decisions to confirm before Step 1

Seven choices are open; each has a recommended default, and the protocol is frozen as v1.0 once they are settled.

- [ ] **Framework.** Recommended: TensorFlow / Keras. Both backbones ship in `keras.applications` with ImageNet weights, and its counts match the review's 15.9 million. Alternative: PyTorch with `timm`, if Safura is more fluent in it.
- [ ] **Brain crop before resizing.** Recommended: yes, as a declared addition to the report. Alternative: the report's plain resize, with the metadata shortcut check reported.
- [ ] **External dataset.** Recommended: screen BDNeuro-MRI v8 and PMRAM, and pick the primary set on screening counts alone. BRISC 2025 only if both fail.
- [ ] **H1 decision rule.** Recommended: ±0.5-point equivalence margin and McNemar significance in at least 3 of 5 seeds.
- [ ] **Compute.** Free Colab, Colab Pro, or Kaggle Notebooks; to be decided after the pilot gives seconds per epoch.
- [ ] **Accounts.** Whose Google Drive and GitHub hold the project, and who runs the notebooks.
- [ ] **Supervisor sign-off.** Prof. Siddiqui approves the changes table before Step 1.

## Sources

- Safura Ali, 7th-semester project report (design, hypotheses, metrics) and the IEEE review paper draft (operators, ablation ladder L0–L4, checks E1–E5).
- [Brain Tumor MRI Dataset, Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and its [dataset card on IEEE DataPort](https://ieee-dataport.org/documents/brain-tumor-mri-dataset): composition, glioma replacement, differing image sizes.
- [BDNeuro-MRI, Mendeley Data, version 8](https://data.mendeley.com/datasets/zwr4ntf94j).
- [PMRAM: Bangladeshi Brain Cancer MRI Dataset, Mendeley Data](https://data.mendeley.com/datasets/m7w55sw88b).
- [BRISC 2025, Zenodo](https://zenodo.org/records/17524350).
- [Benchmarking CNNs, Vision Transformers, and Foundation Models for Explainable Brain Tumor MRI Classification, arXiv 2611.11793](https://arxiv.org/pdf/2611.11793): near-duplicate thresholds, Kaggle test overlap, BDNeuro overlap. Preprint, for planning only.
- [Google Colab alternatives, Thunder Compute](https://www.thundercompute.com/blog/google-colab-alternatives): Colab tiers and limits.
- Parameter counts: `scripts/count_params.py`, Keras 3.15.1 on TensorFlow 2.21, run 23 Nov 2026.
