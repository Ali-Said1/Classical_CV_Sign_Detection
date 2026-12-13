# Classical Computer Vision for Traffic-Sign Restoration & Recognition

An end-to-end, strictly **classical computer vision and classical machine learning** pipeline for restoring and classifying severely degraded traffic-sign images across **7 classes (`0–6`)** with **zero neural networks** and deterministic single-core CPU inference.

> Full technical report: [Classical_CV_Sign_Restoration_&_Detection.pdf](Classical_CV_Sign_Restoration_%26_Detection.pdf)

---

## Traffic-Sign Classes (`0–6`)

| ID | Prefix | Traffic Sign | Base Frames / Tracks |
|---:|:---:|---|---:|
| `0` | `00000` | Speed Limit 20 | 210 / 7 |
| `1` | `00001` | Speed Limit 30 | 2,220 / 74 |
| `2` | `00010` | No Heavy Trucks | 2,010 / 67 |
| `3` | `00011` | Priority at Intersection | 1,320 / 44 |
| `4` | `00035` | Go Straight | 1,200 / 40 |
| `5` | `00014` | Stop | 780 / 26 |
| `6` | `00022` | Bumpy Road | 390 / 13 |

---

## System Overview

1. **8-Stage Conditionally Gated Restoration (`modules/pipeline.py`):** Applies modular classical filters ordered inversely to physical corruption formation—iterative CIE LAB $\gamma{=}1.6$ glare unblending (`glare_remover.py`), Neumann 2D log-Poisson occlusion/shadow peeling (`occlusion_remover.py`), directional rain removal with raw-input seam cross-checks (`rain_remover.py`), bounded Grey-World white balance (`grey_world.py`), luminance/contrast normalization (`contrast.py`), deadzone unsharp masking (`sharpen.py`), and aspect-preserving replicate letterboxing (`resizing.py`).
2. **7-View 8,132-D Classical Representation (`features/`):** Concatenates multi-channel BGR `hog` (1,764), inner `hog_center` (1,764), Hellinger-kernel `rootsift128` BoVW (128), `digit01` left-digit specialist cues (2,456), glare/rain-resilient `color_spatial` (232), `center_robust` LBP+HOG (968), and `digit01_w2` CLAHE+Gabor+diagonal cues (820).
3. **Two-Level Calibrated Ensemble + Dual-View Fusion (`models/ensemble.py`):** Blends a temperature-scaled `HistGradientBoostingClassifier` ($T{=}1.5$) with all-view block-$L_2$ `LogisticRegression`, delegates `{0, 1}` predictions to a mass-conserving `Digit01` specialist, and applies Selective Dual-View Pre-Inpaint Fusion whenever glare or rain triggers.

---

## Key Results (Track-Grouped Unseen Evaluation)

| Evaluation | Accuracy | Weighted F1 | Macro F1 | Key Details |
|---|---:|---:|---:|---|
| **7-Class Clean-Aug Unseen Holdout** (`62,400` -> `1,950` unseen) | **99.49%** | **99.48%** | **98.23%** | `10 / 1,950` errors · `100%` on C3/C4/C6, `98.89%` Stop (C5), `89.66%` Class 0 |
| **7-Class Unaugmented Unseen Holdout** (`6,180` -> `1,950` unseen) | **99.28%** | **99.27%** | **97.52%** | `14 / 1,950` errors · `99.16%` Stop (C5), `99.45%` Bumpy Road (C6), `0` C3/C6 triangle errors |
| **Classes 0–4 Clean-Aug Unseen Holdout** (`n = 1,680`) | **99.64%** | **99.64%** | **97.88%** | `6 / 1,680` errors · `90.00%` minority Class 0 F1 · `25.57 ms/img` |

**Deployed bundle (`model/model_bundle.joblib`):** Fitted identically on all 271 tracks (`80,460` zero-warp clean-then-augment frames) for deployment — **6.84 MiB**, **36.27 ms/img** (`27.6 img/s`) on 1 CPU core.

---

## Quickstart

### 1. Install Dependencies (Python 3.13 CPU-only)
```bash
pip install -r requirements.txt
```

### 2. Run Inference (`predict.py`)
Scans top-level `.png` files in `--input-dir` lexicographically and emits `file_name,class`:
```bash
python predict.py --input-dir <test_images_dir> --output-csv predictions.csv
```

### 3. Train & Package a Bundle (`train.py` or `scripts/train_from_raw.py`)
Run the end-to-end wrapper (`clean -> zero-warp augment -> cache -> train`) directly on a raw dataset folder:
```bash
python scripts/train_from_raw.py --raw-dir "Training Set" --output model/model_bundle.joblib
```
Or run `train.py` directly on a dataset or prebuilt `.npz` cache:
```bash
python train.py --root "Training Set" --model ensemble --output model/model_bundle.joblib
```
Add `--exclude-test-tracks` to hold out `track_id % 4 == 3` for leakage-free track-grouped evaluation.

### 4. Automated Training & Release (GitHub Actions)
A manual `workflow_dispatch` workflow is provided in [`.github/workflows/train-release.yml`](.github/workflows/train-release.yml) for free public-repo CI (`4 vCPU / 16 GB RAM`):
1. Upload a `.zip` of the training set (`<class_id>/*.png` folders) to Google Drive with **"Anyone with the link"** enabled.
2. Open **Actions -> Train & Release Classical CV Model -> Run workflow**, paste the Google Drive link and desired release tag (e.g. `v1.0.0`).
3. The workflow downloads the `.zip`, runs `scripts/train_from_raw.py`, and publishes `model_bundle.joblib` + `.sha256` checksum directly as a **GitHub Release**.

---

## Repository Structure

```text
├── .github/workflows/train-release.yml     # GitHub Actions train-from-Drive & release workflow
├── predict.py                              # Offline CLI inference entry point
├── train.py                                # Pipeline + feature + ensemble training CLI
├── modules/                                # 8-stage SignCleaningPipeline & individual filters
├── features/                               # 7-view classical CV descriptor extractors (8,132-D)
├── models/                                 # EnsembleHelperClassifier & classical ML baselines
├── model/model_bundle.joblib               # Pre-trained 7-class classical bundle (6.84 MiB)
├── runners/                                # Standalone stage runners & model training scripts
├── scripts/                                # Wrapper (`train_from_raw.py`), cache & augmentation tools
├── Classical_CV_Sign_Restoration_&_Detection.pdf
└── requirements.txt
```

---

## Authors

**[Ali Said](https://github.com/Ali-Said1) · [Seif Atef](https://github.com/seif-a096) · [Ahmed Mahmoud Elnaggar](https://github.com/The-Naggar) · [Habiba Mahmoud](https://github.com/HabibaMahmoud2005)**  
Cairo University — Faculty of Engineering, Computer Engineering Department
