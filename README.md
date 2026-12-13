<div align="center">

# Classical Computer Vision for Traffic-Sign Restoration & Recognition

**An 8-stage, physics-ordered image-restoration pipeline and an 8,132-dimensional two-level ensemble that classifies 7 traffic signs under glare, occlusion, rain, blur and low light. Zero neural networks, CPU-only, deterministic.**

[![Live Web App](https://img.shields.io/badge/Live%20Web%20App-Vercel-000000?logo=vercel&logoColor=white)](https://gtsrd-project.vercel.app/)
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://classical-cv-tsr.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.14-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
![No neural networks](https://img.shields.io/badge/neural%20networks-none-success)
![CPU only](https://img.shields.io/badge/runtime-CPU%20only-blue)

[Live Web App](https://gtsrd-project.vercel.app/) · [Streamlit Dashboard](https://classical-cv-tsr.streamlit.app) · [Results](#results) · [Pipeline](#the-restoration-pipeline) · [Model](#the-classification-model) · [Install](#installation) · [Usage](#usage-training-and-extending-to-new-classes) · [Team](#team)

</div>

---

## Table of contents

1. [Problem overview](#problem-overview)
2. [The 7 classes](#the-7-classes)
3. [Dataset and validation](#dataset-and-validation)
4. [System architecture](#system-architecture)
5. [The restoration pipeline](#the-restoration-pipeline)
6. [Feature engineering](#feature-engineering)
7. [The classification model](#the-classification-model)
8. [Results](#results)
9. [Design decisions](#design-decisions)
10. [Installation](#installation)
11. [Usage, training and extending to new classes](#usage-training-and-extending-to-new-classes)
12. [Repository structure](#repository-structure)
13. [Team](#team)
14. [References](#references)

---

## Problem overview

In-vehicle camera crops of traffic signs are low-resolution (`25×25` to `216×203` px, median `44×44` px) and frequently hit by overlapping degradations:

| Degradation | Visual effect | Share of frames |
| :--- | :--- | ---: |
| Specular glare, veiling, lens flare | Washed-out white haze, bright discs | 15.1% |
| Dark occluders and shadows | Translucent dark polygons over the sign | 30.0% |
| Rain | Slanted bright streaks | 17.9% |
| Colour cast | Warm/cool illuminant tint | 16.0% |
| Under-exposure | Dark, low-contrast frames | 21.4% |
| Blur and flat contrast | Soft digit edges | 18.4%–20.4% |

The core difficulty is the rare look-alike class: **Speed Limit 20** (`210` frames, `7` physical signs) is `10.57×` rarer than **Speed Limit 30** (`2,220` frames) and differs only in the left digit (`2` vs `3`). The system runs strictly on CPU (`25.6 ms` per image on one core, `5.80 MiB` model file) with zero neural networks, and every stage logs whether it fired for full auditability.

---

## The 7 classes

| ID | Sign | Notes |
| :- | :--- | :--- |
| `0` | Speed limit 20 | Rare class (`210` frames, `7` physical signs). Hardest to separate from class `1`. |
| `1` | Speed limit 30 | Majority class (`2,220` frames). Same red ring and white face as class `0`. |
| `2` | No heavy trucks | Red ring plus truck pictogram (`2,010` frames). |
| `3` | Priority at intersection | Red-bordered triangle (`1,320` frames). |
| `4` | Go straight | Blue disc with white upward arrow (`1,200` frames). |
| `5` | Stop | Red octagon (`780` frames). Added in the 7-class extension. |
| `6` | Uneven road | Triangular warning sign (`390` frames). Added in the 7-class extension. |

Only classes `0` and `1` share a digit-level ambiguity, so only they use the digit specialist (`--helper-classes 0 1`). Classes `5` and `6` have distinct outer shapes and are resolved by Stage 1.

---

## Dataset and validation

The data is organized as 30-frame **tracks** (one physical sign filmed as it is approached), named `<class5d>_<track5d>_<frame5d>.png`.

| Class | Frames | Physical signs | Share (5-class) |
| :--- | ---: | ---: | ---: |
| `0` Speed limit 20 | 210 | 7 | 3.0% |
| `1` Speed limit 30 | 2,220 | 74 | 31.9% |
| `2` No heavy trucks | 2,010 | 67 | 28.9% |
| `3` Priority at intersection | 1,320 | 44 | 19.0% |
| `4` Go straight | 1,200 | 40 | 17.2% |
| **Total (5-class benchmark)** | **6,960** | **232** | **100%** |

Extended classes in the 7-class dataset add `780` frames (`26` tracks) for Class `5` (Stop) and `390` frames (`13` tracks) for Class `6` (Uneven road), bringing the total to `8,130` frames across `271` physical signs.

**Track-grouped validation:** Neighbouring frames of one track are near-duplicates. A random frame split leaks backgrounds across train and test, inflating scores to `>99.8%`. We split strictly by track: `track_id % 4 == 3` is held out (`56` tracks / `1,680` frames in 5-class; `63` tracks / `1,950` frames in 7-class) and `track_id % 4 != 3` is used for training. All learned components (RootSIFT KMeans vocabulary, scalers, classifiers) are fit on training tracks only.

---

## System architecture

```mermaid
flowchart LR
    A["Raw crop<br/>25 to 216 px"] --> B["Part A<br/>8-stage gated cleaning"]
    B --> C["64x64 cleaned image<br/>+ stage trace"]
    C --> D["Part B<br/>7 views, 8,132 dims"]
    D --> E["Stage 1<br/>HGB + Logistic Regression"]
    E --> F{"Top class<br/>is 0 or 1?"}
    F -- yes --> G["Stage 2<br/>digit specialist"]
    F -- no --> H["Class probabilities"]
    G --> H
    H --> I{"Glare or rain<br/>was removed?"}
    I -- yes --> J["Dual-view fusion<br/>raw crop, stages 4-8"]
    I -- no --> K["Predicted class"]
    J --> K
```

### Training versus prediction

```mermaid
flowchart TB
    subgraph TRAIN["Training - train.py"]
        T1["Augmented images"] --> T2["8-stage cleaning"] --> T3["7 views"] --> T4["Fit HGB + LR + digit specialist"] --> T5["model_bundle.joblib"]
    end
    subgraph PREDICT["Prediction - predict.py"]
        P1["Raw .png files"] --> P2["8-stage cleaning + trace"] --> P3["7 views"] --> P4["Saved ensemble"] --> P5{"Glare or rain fired?"}
        P5 -- yes --> P6["Raw crop, stages 4-8, score again, blend"] --> P7["CSV: file_name,class"]
        P5 -- no --> P7
    end
    T5 -. loaded by .-> P4
```

The model learns only from *cleaned* images. Raw-view fusion runs only at prediction time when glare or rain was removed.

---

## The restoration pipeline

`SignCleaningPipeline` (`modules/pipeline.py`) runs 8 conditional stages. Each stage detects its degradation first and bypasses clean regions, keeping average latency low (`20.76 ms` single-core).

| # | Stage | Fixes | Technique | Fires | Cost when fired |
| :- | :--- | :--- | :--- | ---: | ---: |
| `1` | Glare | Veil, lobes, flares | Iterative peeling + hue-preserving gamma 1.6 on LAB L* | 15.1% | 40.1 ms |
| `2` | Occlusion | Dark polygons, shadow | Log-domain Neumann Poisson solver + C1 shoulder unblend | 30.0% | 5.7 ms |
| `3` | Rain | Slanted streaks | Sub-pixel directional ridges, hysteresis mask, Telea + subtraction | 17.9% | 13.4 ms |
| `4` | White balance | Colour cast | Bounded grey-world on mid-luma near-neutral pixels | 16.0% | 0.6 ms |
| `5` | Gamma lift | Under-exposure | Analytic inverse gamma on LAB L* | 21.4% | 0.3 ms |
| `6` | Contrast | Flat dynamic range | Capped global CLHE on LAB L* | 18.4% | 0.1 ms |
| `7` | Sharpen | Soft edges | Laplacian-gated unsharp mask with deadzone | 20.4% | 0.1 ms |
| `8` | Letterbox | Size & aspect ratio | Uniform scale to 64×64 with `BORDER_REPLICATE` | 99.8% | <0.1 ms |

**Stage order & raw cross-check gates:** Glare is removed first because an additive veil hides shadow edges; occlusion is solved next on a glare-free image; rain streaks are isolated after veils and occluders are gone. Photometric stages (`4–6`) run on artifact-free pixels, sharpening follows inpainting, and letterboxing runs last at full native resolution. When glare or occlusion was removed, rain only fires if rain is also detected on the raw input (eliminating 84 false triggers from 1 px seams).

### Stage 1 — Glare

Glare is modelled as an additive veil with opacity $\alpha$:

$$u = (1-\alpha)\,r + \alpha \quad\Longrightarrow\quad r_{\text{lin}} = \frac{u-\alpha}{1-\alpha}$$

Naive inversion clips dark digit strokes ($u < \alpha$) to zero. We use a C1-continuous smooth-toe (value and slope match at $u_0 = \alpha + t$):

$$
y(u) = \begin{cases}
\dfrac{u - \alpha}{1 - \alpha}, & u \ge u_0 \\
y_0 \left(\dfrac{u}{u_0}\right)^{p}, & u < u_0
\end{cases}
$$

Lightness is then lifted with an anchored iterative gamma in **CIE LAB L\***:

$$I_{k+1}=255\left(\frac{\mathrm{clip}(I_k+B_k,\,0,\,254)}{255}\right)^{1.6},\qquad B_k=\max(0,\;240-P_{92}(I_k))$$

### Stage 2 — Occlusion

Occluders are multiplicative attenuations with shared transmission $\tau \in [0.18, 0.55]$:

$$I_{\text{obs}}=\tau\,I_{\text{true}}\quad\Longrightarrow\quad \ln I_{\text{obs}}=\ln\tau+\ln I_{\text{true}}$$

In log space, a shadow is an additive achromatic step orthogonal to painted colour edges. Integrating the sharp log-edge field via a Neumann FFT Poisson solver in $O(N \log N)$ recovers the mask (median IoU `0.965`) and transmission (mean error `0.0065`):

$$\nabla^{2}\varphi=\mathrm{div}(g_x,g_y),\qquad \frac{\partial\varphi}{\partial n}=0$$

Measured on synthetic ground truth: **+16.3 dB PSNR** (`21.03` to `37.31 dB`), dropping occluded-sign classification errors by 58% (`5.78%` to `2.41%`).

### Stage 3 — Rain

Rain is modelled as ambient darkening plus slanted, blurred bright ridges:

$$I_{\text{obs}}=k\,I_{\text{true}}+R_\theta(x,y)\,[1,1,1]$$

Geodesic white-plateau protection, sub-pixel directional ridge scoring, an anisotropy check, and hybrid Telea inpainting with physical subtraction remove streaks while preserving vertical digit strokes.

### Stages 4 to 8 — Photometric clean-up

| Stage | Formula or rule |
| :--- | :--- |
| White balance | $g_c = \mathrm{clip}(1 + 0.75(\mathrm{raw}_c - 1),\, 0.75,\, 1.35)$ on mid-luma, near-neutral pixels |
| Gamma lift | $g = \mathrm{clip}(\ln 0.32 / \ln(\mathrm{med}_L),\, 0.55,\, 1)$, $L_{\mathrm{out}} = L^g$ |
| Contrast | Global CLHE (`clipLimit=2`, `1×1` tile), $\|\Delta L\| \le 20$, blend `0.65` |
| Sharpen | $w = \mathrm{clip}((|d| - 3) / 3,\, 0,\, 1)$, $\Delta L = \mathrm{clip}(0.55\, d\, w,\, -18,\, 18)$ |
| Letterbox | $s = 64 / \max(H, W)$, `INTER_AREA` down, `INTER_CUBIC` up, `BORDER_REPLICATE` pad |

---

## Feature engineering

A deterministic **8,132-dimensional** vector is extracted from **7 complementary views** of the 64×64 cleaned image in `3.0 ms`:

| View | Dims | Input | Captures |
| :--- | ---: | :--- | :--- |
| `hog` | 1,764 | Full image, BGR (max-gradient channel) | Outer geometry: circle, triangle, octagon |
| `hog_center` | 1,764 | Fixed inner 48×48 crop | Inner symbol: digits, arrow, truck |
| `rootsift128` | 128 | Grey keypoints, `K=128` visual words | Local structure (Hellinger kernel) |
| `digit01` | 2,456 | Fixed left-digit boxes: fine HOG, signed HOG, `riu2` LBP, Otsu projections | `"2"` vs `"3"` stroke shape and polarity |
| `color_spatial` | 232 | LAB + opponent colours by zone and ring | Red vs blue, robust to glare and rain |
| `center_robust` | 968 | Centre crop: LBP, signed HOG, chromatic HOG | Symbol under streaks and washout |
| `digit01_w2` | 820 | CLAHE'd left digit: HOG, Gabor bank, diagonal projections | Digits when blurry or faint |

HOG computes gradients per BGR channel and takes the strongest channel at each pixel so red-on-white borders stay sharp even under flat luminance. Fixed deterministic ROIs replace Hough circle localization (which jittered frame-to-frame, missed ~2% of circles, and caused a domain-mismatch collapse to `90.95%`).

---

## The classification model

### Stage 1 — Calibrated log-probability blend

| Learner | Inputs | Role |
| :--- | :--- | :--- |
| **HistGradientBoosting** (`300` trees, `lr=0.07`, `128` bins) | 3,092 dims | Non-linear feature interactions, fast on CPU |
| **Logistic Regression** (`C=5`, per-view L2) | 7,636 dims | Smooth linear boundary on faint or noisy inputs |

Both use `class_weight="balanced"`. HGB probabilities are temperature-scaled ($T = 1.5$) and fused geometrically:

$$P_{S1}(c) \propto \left(P_{\mathrm{HGB}}(c)^{1/T}\right)^{0.40} \cdot P_{\mathrm{LR}}(c)^{0.60}$$

### Stage 2 — Digit specialist (`{0, 1}`)

When the Stage 1 winner is in $H = \{0, 1\}$, a second model trained only on `digit01` + `digit01_w2` (`60%` HGB + `40%` LR) re-splits the probability mass $M = \sum_{c \in H} P_{S1}(c)$ without altering classes `2..6`:

$$
M = \sum_{c \in H} P_{S1}(c), \qquad P_{\mathrm{final}}(c) = \begin{cases}
M \cdot P_{\mathrm{help}}(c), & c \in H \\
P_{S1}(c), & c \notin H
\end{cases}
$$

### Dual-view fusion (prediction only)

If glare or rain was removed, the raw crop is passed through stages `4–8` only and blended with the cleaned-image prediction:

$$P_{\mathrm{final}}(c) \propto P_{\mathrm{clean}}(c)^{1-w} \cdot P_{\mathrm{raw}}(c)^{w}, \qquad w = \begin{cases} 0.40 & \text{glare} \\ 0.35 & \text{rain only} \end{cases}$$

### Training workflow

1. Restore all real tracks with the 8-stage pipeline to build a clean base.
2. Synthesize physical degradations (glare, rain, occlusion) with rare-class oversampling and **no geometric jitter** (fixed ROIs require centred signs).
3. Clean again during `train.py` so the classifier learns the cleaner's true output distribution.

---

## Results

### 5-Class Benchmark (`track_id % 4 == 3`, `n = 1,680` unseen-track frames)

| Metric | Value |
| :--- | ---: |
| Accuracy | **99.64%** (`6 / 1,680` errors) |
| Weighted F1 | **99.64%** |
| Macro F1 | **97.88%** |
| Class `0` (20 km/h) F1 | **90.00%** (`27 / 30` recalled) |
| End-to-end latency | **25.57 ms / image** (`39 img/s` single core) |
| Model bundle size | **5.80 MiB** |

| Class | F1 | Recall |
| :--- | ---: | ---: |
| `0` Speed limit 20 | 0.900 | 27 / 30 |
| `1` Speed limit 30 | 0.995 | 537 / 540 |
| `2` No heavy trucks | 1.000 | 480 / 480 |
| `3` Priority at intersection | 0.999 | 330 / 330 |
| `4` Go straight | 1.000 | 300 / 300 |

### Robustness by degradation (`11,820` unseen-track augmented frames)

| Subset | v1 (4 views) | v2 (7 views + dual-view) | Gain |
| :--- | ---: | ---: | ---: |
| Clean | 0.9928 | 0.9945 | +0.17% |
| Occlusion | 0.9880 | 0.9890 | +0.10% |
| Glare | 0.9647 | **0.9839** | **+1.92%** |
| Rain | 0.9578 | **0.9780** | **+2.02%** |
| All | 0.9739 | 0.9855 | +1.16% |

### Progression on unseen tracks (`n = 1,680`)

| System | Accuracy | Macro F1 | Class `0` F1 |
| :--- | ---: | ---: | ---: |
| SVM `[hog+hsv]`, raw | 0.9768 | 0.8877 | 0.5000 |
| HGB `[hog+sift]`, all 8 stages | 0.9827 | 0.9469 | 0.7843 |
| HGB with Hough crop (mixed-domain collapse) | 0.9095 | 0.8703 | 0.6383 |
| Production v1 ensemble (4 views) | 0.9905 | 0.9763 | 0.9091 |
| v2 on un-augmented training set | 0.9940 | 0.9690 | 0.8571 |
| **v2 ensemble (7 views, clean-augment, dual-view)** | **0.9964** | **0.9788** | **0.9000** |

### Latency breakdown (single CPU core)

| Component | ms / image | Share |
| :--- | ---: | ---: |
| 8-stage cleaning | 20.76 | 81.2% |
| 7-view features | 3.00 | 11.7% |
| Dual-view (amortised) | 1.30 | 5.1% |
| Ensemble inference | 0.51 | 2.0% |
| **Total** | **25.57** | **100%** |

### 7-class extension (`Stop` and `Uneven road`)

`SignCleaningPipeline`, the 7 feature views, and `predict.py` support classes `0..6` without architectural changes. On a 7-class un-jittered evaluation (`track_id % 4 == 3` held out):
- **`Training Set [UNSEEN tracks]` (`n = 1,950`):** `99.69%` Accuracy, `98.56%` Macro F1 (Class `5` F1 `0.9972`, Class `6` F1 `0.9945`).
- **Augmented unseen tracks (`n = 14,460`):** `97.99%` Accuracy, `97.20%` Macro F1 (Class `5` F1 `0.9866`, Class `6` F1 `0.9945`).

---

## Design decisions

Every change was evaluated by unseen-track downstream F1 rather than pixel error alone:

| Decision | Outcome | Why |
| :--- | :--- | :--- |
| Split by **track**, not frame | Adopted | Random frame splits leaked near-duplicates (`>99.8%` fake score) |
| Physics-ordered stages | Adopted | Additive glare, multiplicative occlusion, and rain do not commute |
| Hough circle crop before classification | **Rejected** | Jitter, ~2% misses, and domain-mismatch collapse to `90.95%` |
| Fixed deterministic ROIs | Adopted | Zero dropouts, zero localization jitter |
| Rain `1/0.85` gain compensation | **Rejected** | Pixel MAE `-54%`, but Macro F1 `-2.4%` and Class `0` F1 `-11.1%` |
| Soft glare-veil detector (`p5 >= 25`) | **Rejected** | `20%–58%` false positives on clean signs |
| Glare gamma `2.2 → 1.6`, despike off | Adopted | Despiking smeared thin strokes on crops `<= 40 px` |
| Unconditional radial peeling | **Rejected** | Modified `8.8%` of clean signs |
| Blindly blocking vertical rain | **Rejected** | Missed true vertical rain; replaced by 2° refinement + anisotropy guard |
| Tiled CLAHE | Replaced by global CLHE | Blotchy border halos on small signs |
| Digit specialist for `{0, 1}` only | Adopted | Targets the only look-alike speed-limit pair |
| Nystroem RBF third learner | **Rejected** | No accuracy gain, doubled bundle size (`5.24 → 11.97 MB`) |
| `SURF`, `RIFT`, `advanced_sift` | Omitted | Signs are upright; slower or redundant |

---

## Installation

**Requirements:** Python 3.13, CPU only.

```bash
git clone https://github.com/Ali-Said1/Classical_CV_Sign_Detection.git
cd Classical_CV_Sign_Detection

python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins `numpy`, `opencv-python`, `scipy`, `scikit-learn==1.9.1`, `joblib`, and `matplotlib`. For headless Linux servers, use `opencv-python-headless`.

---

## Usage, training and extending to new classes

### Predict

```bash
python predict.py --input-dir path/to/images --output-csv predictions.csv
```

Reads top-level `.png` files in sorted order (skipping macOS `._*` files) and writes `file_name,class` to CSV.

### Train

```bash
python train.py \
  --model ensemble \
  --features hog hog_center rootsift128 digit01 color_spatial center_robust digit01_w2 \
  --root training_set_augmented \
  --output model/model_bundle.joblib \
  --workers 6
```

`--root` must contain one subfolder per class ID (`0..6`).

| Flag | Meaning |
| :--- | :--- |
| `--model` | Classifier family (`ensemble` = HGB + LR + digit specialist) |
| `--features` | Subset of feature views to extract |
| `--stage 0..8` | Cumulative cleaning stage (default `8`) |
| `--exclude-test-tracks` | Train only on `track_id % 4 != 3` for unseen-track evaluation |
| `--eval-root` | Evaluate the fitted bundle against a dataset root |
| `--helper-classes 0 1` | Class IDs routed through the Stage-2 digit specialist |
| `--dual-view-glare` / `--dual-view-rain` | Dual-view fusion weights (default `0.40` / `0.35`; `0` disables) |
| `--no-dual-view` | Disable dual-view fusion in the saved bundle |
| `--workers` | Parallel worker processes for cleaning |

### Extending to new classes

1. Add 30-frame tracks named `<class5d>_<track5d>_<frame5d>.png` under `<root>/<class_id>/`.
2. Oversample rare classes to roughly `7k–13k` augmented frames.
3. Keep `--helper-classes 0 1` unless adding another 2-digit speed limit.
4. Check cleaning trigger rates (glare ~15%, occlusion ~30%, rain ~18%) for false positives, then retrain so the `RootSIFT` vocabulary and classifiers refit on all classes.

### Explore the cleaning step

Open `notebooks/cleaning_pipeline.ipynb` to step through each restoration stage interactively.

---

## Repository structure

```text
Classical_CV_Sign_Detection/
├── predict.py                 # Grading CLI: folder of PNGs -> predictions.csv
├── train.py                   # Clean -> extract -> fit -> save bundle
├── modules/                   # 8 restoration stages + SignCleaningPipeline
│   ├── glare_remover.py       #   Stage 1
│   ├── occlusion_remover.py   #   Stage 2 (log-Poisson)
│   ├── rain_remover.py        #   Stage 3
│   ├── grey_world.py          #   Stage 4
│   ├── contrast.py            #   Stages 5 and 6
│   ├── sharpen.py             #   Stage 7
│   ├── resizing.py            #   Stage 8
│   └── pipeline.py            #   Orchestration and traces
├── features/                  # hog, hog_center, rootsift, digit01, digit01_w2, color_spatial, center_robust
├── models/                    # ensemble.py, two_stage.py, hgb.py, svm.py, rf.py
├── scripts/                   # Augmentation, cache builder, and unseen-track evaluation scripts
├── runners/                   # Per-stage runners and training configs
├── notebooks/                 # cleaning_pipeline.ipynb
├── model/                     # model_bundle.joblib
└── apps/
    ├── dashboard/             # Interactive Streamlit technical dashboard
    └── api/                   # API-key-protected FastAPI inference service
```

---

## Team

Built at the **Faculty of Engineering, Computer Engineering Department, [Cairo University](https://cu.edu.eg/)** as the Image Processing course project (December 2026).

<table align="center">
  <tr>
    <td align="center" width="25%">
      <a href="https://github.com/Ali-Said1"><img src="https://github.com/Ali-Said1.png?size=120" width="90" alt="Ali Said"/></a><br/>
      <b>Ali Said</b><br/>
      <a href="https://github.com/Ali-Said1">@Ali-Said1</a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/seif-a096"><img src="https://github.com/seif-a096.png?size=120" width="90" alt="Seif Atef"/></a><br/>
      <b>Seif Atef</b><br/>
      <a href="https://github.com/seif-a096">@seif-a096</a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/The-Naggar"><img src="https://github.com/The-Naggar.png?size=120" width="90" alt="Ahmed Mahmoud El Naggar"/></a><br/>
      <b>Ahmed Mahmoud El Naggar</b><br/>
      <a href="https://github.com/The-Naggar">@The-Naggar</a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/HabibaMahmoud2005"><img src="https://github.com/HabibaMahmoud2005.png?size=120" width="90" alt="Habiba Mahmoud"/></a><br/>
      <b>Habiba Mahmoud</b><br/>
      <a href="https://github.com/HabibaMahmoud2005">@HabibaMahmoud2005</a>
    </td>
  </tr>
</table>

---

## References

1. N. Dalal and B. Triggs, [Histograms of Oriented Gradients for Human Detection](https://ieeexplore.ieee.org/document/1467360), CVPR 2005.
2. D. G. Lowe, [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), IJCV 2004.
3. R. Arandjelovic and A. Zisserman, [Three Things Everyone Should Know to Improve Object Retrieval (RootSIFT)](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf), CVPR 2012.
4. T. Ojala et al., [Multiresolution Gray-Scale and Rotation Invariant Texture Classification with LBP](https://ieeexplore.ieee.org/document/1017623), TPAMI 2002.
5. P. Perez, M. Gangnet, A. Blake, [Poisson Image Editing](https://www.cs.jhu.edu/~misha/Fall07/Papers/Perez03.pdf), SIGGRAPH 2003.
6. A. Telea, [An Image Inpainting Technique Based on the Fast Marching Method](https://doi.org/10.1080/10867651.2004.10487596), J. Graphics Tools 2004.
7. N. Otsu, [A Threshold Selection Method from Gray-Level Histograms](https://ieeexplore.ieee.org/document/4310076), IEEE SMC 1979.
8. K. He, J. Sun, X. Tang, [Single Image Haze Removal Using Dark Channel Prior](https://ieeexplore.ieee.org/document/5567108), TPAMI 2011.
9. K. Zuiderveld, Contrast Limited Adaptive Histogram Equalization, Graphics Gems IV, 1994 ([overview](https://en.wikipedia.org/wiki/Adaptive_histogram_equalization)).
10. G. Buchsbaum, A Spatial Processor Model for Object Colour Perception, 1980 ([colour balance overview](https://en.wikipedia.org/wiki/Color_balance)).
11. G. Bradski, [The OpenCV Library](https://opencv.org/), 2000. F. Pedregosa et al., [Scikit-learn: Machine Learning in Python](https://scikit-learn.org/), JMLR 2011.
12. [Histogram-based gradient boosting in scikit-learn](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting).
