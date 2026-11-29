# Safura's Study: Datasets and Stepwise Research Plan

> **Snapshot of the Claude Doc, 29 Nov 2026** ([live version](https://claude.ai/artifact/MmjKDjbkLCrTMHKMw4aDti)).
> Step 1 is now implemented in `notebooks/00_setup_download.ipynb`; Keras was chosen.

Nov 25, 2026 · @Ahad

Safura's study uses three datasets and runs in 14 steps, from setup to the write-up. Full detail is in the [research protocol](https://claude.ai/artifact/5SeeZi8cVYWdpVFfWviizy).

## Datasets

The Kaggle dataset trains and tests the models, Figshare only helps with patient IDs and tumor masks, and PMRAM is the outside test.

| Dataset | Images | What it is used for |
| --- | --- | --- |
| [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Masoud Nickparvar) | 7,023 in four classes (glioma, meningioma, pituitary, no tumor): 5,712 Training, 1,311 Testing | Main dataset, for training, validation and the internal test |
| Figshare brain tumor dataset (Cheng et al.) | 3,064 images from 233 patients, with patient IDs and tumor masks | Helper only, never a test set. It shows which Kaggle images come from the same patient, and whether Grad-CAM heatmaps fall on the tumor |
| [PMRAM](https://data.mendeley.com/datasets/m7w55sw88b) (Bangladeshi hospitals, Mendeley) | 1,600 original images, 400 per class | External test. Only the original images, not the 6,000 augmented copies |

- **External backup:** if PMRAM shares many images with Kaggle, use the [BDNeuro-MRI](https://data.mendeley.com/datasets/zwr4ntf94j) images that pass the same check.
- **Not used for testing:** Figshare, SARTAJ and Br35H. They are already inside the Kaggle dataset.
- **Kaggle version:** download the version with exactly 7,023 images. A newer version may exist under the same name.

Ahad's study uses the same main and external datasets, so the two papers rest on comparable data. Safura's study keeps Kaggle's official test folder and Ahad's re-splits the data, which keeps the two papers different.

## Steps

The test folder stays closed until all training is finished (Step 10), and each step has its own Colab notebook.

1. **Setup** (notebook 00). Create the Drive folder and GitHub repo, install fixed library versions, download the three datasets and record a hash of every file.
2. **Check the data** (notebook 01). Count images and image sizes per class. Then test whether image size alone can predict the class; if it can, that is a shortcut the models could exploit.
3. **Remove duplicates** (notebook 01). Find exact and near-duplicate images. Remove from Training any image that copies a Test image, and keep the Test folder unchanged.
4. **Match patients** (notebook 02). Match Kaggle tumor images to Figshare to get their patient IDs and tumor masks.
5. **Splits** (notebook 03).
   - Take 15% of Training as the validation set, keeping duplicate and same-patient images on the same side.
   - Make 5 cross-validation folds.
   - Check PMRAM for overlap with Kaggle.
6. **Preprocessing.** Crop each image to the brain, make it square and resize it to 224 × 224. Apply augmentation to training images only.
7. **Build the models** (notebook 04).
   - MobileNetV3 alone and EfficientNetV2 alone.
   - Soft voting of the two.
   - L1: the two backbones' features joined (concatenation).
   - L2: L1 plus attention.
   - L3: L1 plus the gate.
   - L4: the proposed model, with attention and the gate.
   - L1 to L4 all have the same size, 17.34 million parameters.
   - One short trial run measures training time.
8. **Tune** (notebook 05). Tune the learning rate and dropout on L1 only, in 6 runs, then freeze those settings for every model.
9. **Train** (notebook 06). Run 6 models × 5 seeds (30 runs), plus 10 cross-validation runs. The test folder is not opened at this stage.
10. **Test once** (notebook 07). Predict the test images, compute the metrics and run the statistical tests for H1 and H2.
11. **Calibration and cost** (notebook 08).
    - ECE and Brier score, before and after temperature scaling.
    - Parameter count, FLOPs and inference time.
12. **Explainability** (notebook 09).
    - Grad-CAM for each backbone, and how much of each heatmap falls on the tumor.
    - A sanity check, the gate weights and SHAP.
13. **External test** (notebook 10). Run the trained models on the checked PMRAM images. This answers H3.
14. **Write up** (notebook 11). Tables, figures and the paper.

## Before Step 1

Three choices need settling before notebook 00 is written.

- [ ] Keras or PyTorch (recommended: Keras)
- [ ] Free Colab or Colab Pro
- [ ] Prof. Siddiqui approves the changes from the report
