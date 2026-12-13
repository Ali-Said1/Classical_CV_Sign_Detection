<div align="center">

# 🚦 Classical Computer Vision for Traffic-Sign Restoration & Recognition

**An 8-stage, physics-ordered image-restoration pipeline and an 8,132-dimensional two-level ensemble that classifies 7 traffic signs under glare, occlusion, rain, blur and low light. Zero neural networks, CPU-only, deterministic.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.14-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
![No neural networks](https://img.shields.io/badge/neural%20networks-none-success)
![CPU only](https://img.shields.io/badge/runtime-CPU%20only-blue)
[![Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP-NAME.streamlit.app)

<!-- Replace the Streamlit link above with your deployed app URL (see "Deploy the dashboard"). -->

[Results](#-results) · [Pipeline](#-the-restoration-pipeline) · [Model](#-the-classification-model) · [Install](#-installation) · [Dashboard](#-interactive-dashboard) · [Team](#-team)

</div>

---

## 📌 TL;DR

|                |                                                                                                                                                                                                                |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Problem**    | Read traffic signs from low-resolution in-vehicle camera crops that are hit by glare, dark occluders, rain streaks, colour casts, under-exposure and blur, at 25 to 216 px, with a 10x rare class.             |
| **Constraint** | 100% classical CV and classical ML: no CNNs, no pretrained embeddings. CPU-only, offline, Python 3.13.                                                                                                         |
| **Solution**   | Restore first (8 gated physics-based stages), describe second (7 hand-built feature views), classify third (calibrated HGB + Logistic Regression ensemble with a digit specialist and a raw-view fusion step). |
| **Result**     | **99.64% accuracy, 97.88% macro F1, 90.00% F1 on the rare 20 km/h class** on 1,680 frames from physical signs the model never saw (5-class benchmark). 6 errors out of 1,680.                                  |
| **Cost**       | **25.6 ms per image on one CPU core**, **5.80 MiB** model file. 1,000 images in about 26 s on a single core.                                                                                                   |

<div align="center">
<img src="assets/diagrams/pipeline_overview.svg" alt="End-to-end pipeline" width="100%"/>
</div>

---

## 📚 Table of contents

1. [The problem and why it matters](#-the-problem-and-why-it-matters)
2. [The 7 classes](#-the-7-classes)
3. [Dataset and EDA](#-dataset-and-eda)
4. [System architecture](#-system-architecture)
5. [The restoration pipeline](#-the-restoration-pipeline)
6. [Feature engineering](#-feature-engineering)
7. [The classification model](#-the-classification-model)
8. [Results](#-results)
9. [Design decisions that mattered](#-design-decisions-that-mattered)
10. [Limitations (read this)](#-limitations)
11. [Installation](#-installation)
12. [Usage, training and extending to new classes](#-usage-training-and-extending-to-new-classes)
13. [Interactive dashboard](#-interactive-dashboard)
14. [Repository structure](#-repository-structure)
15. [Skills demonstrated](#-skills-demonstrated)
16. [Team](#-team)
17. [References](#-references)

---

## 🎯 The problem and why it matters

Cameras on vehicles do not see clean sign photos. They see **small, blurry crops** where several things go wrong at the same time:

| Degradation                            | What it looks like                      | Share of frames |
| -------------------------------------- | --------------------------------------- | --------------- |
| ☀️ Specular glare, veiling, lens flare | washed-out white haze, bright discs     | 15.1%           |
| 🌑 Dark occluders and shadows          | translucent dark polygons over the sign | 30.0%           |
| 🌧️ Rain                                | slanted bright streaks                  | 17.9%           |
| 🎨 Colour cast                         | warm/cool illuminant tint               | 16.0%           |
| 🌙 Under-exposure                      | dark, low-contrast frames               | 21.4%           |
| 🔍 Blur and flat contrast              | soft digit edges                        | 18.4% to 20.4%  |

The hard part is not the easy 99%. It is the **rare, look-alike class**: _Speed Limit 20_ is 10.6x rarer than _Speed Limit 30_ and differs only in the left digit ("2" vs "3"). A model that ignores this scores high accuracy and is still unsafe.

### Business view

| Question a stakeholder asks               | How this project answers it                                                                                             |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| _Can it run on cheap hardware?_           | CPU only, single core, 25.6 ms per image, 5.80 MiB model. No GPU bill.                                                  |
| _Can we explain a wrong prediction?_      | Every stage is a documented formula and logs whether it fired (a trace). Failures can be traced to a stage.             |
| _Is it deterministic and auditable?_      | Same input gives same output. No random augmentation at inference, no learned restoration weights.                      |
| _Does it fail quietly on the rare class?_ | Evaluation tracks weighted F1, macro F1 **and** per-class F1, and the design is tuned on the hard 20 vs 30 pair.        |
| _Will the score hold up?_                 | Validation is split by **physical sign** (track), not by frame, because random splits inflated scores to a fake >99.8%. |

Applicable settings: driver assistance research, fleet dashcams, road-asset inventory and mapping, and any edge deployment where a neural network is too heavy or too opaque.

> **Why classical on purpose?** The brief required zero neural networks. That constraint turned into the project's strength: every design choice is motivated by physics or by measured downstream accuracy, which is exactly what makes it explainable.

---

## 🛑 The 7 classes

<div align="center">
<img src="assets/diagrams/classes.svg" alt="The 7 traffic-sign classes" width="100%"/>
</div>

| ID  | Sign                     | Notes                                                                        |
| --- | ------------------------ | ---------------------------------------------------------------------------- |
| 0   | Speed limit 20           | Rare class (210 frames, 7 physical signs). Hardest to separate from class 1. |
| 1   | Speed limit 30           | Majority class (2,220 frames). Same ring and white face as class 0.          |
| 2   | No heavy trucks          | Red ring plus truck pictogram.                                               |
| 3   | Priority at intersection | Triangle.                                                                    |
| 4   | Go straight              | Blue disc, white arrow.                                                      |
| 5   | Stop                     | Octagon. Added in the 7-class extension.                                     |
| 6   | Uneven road              | Yellow triangle with bumps. Added in the 7-class extension.                  |

Only classes 0 and 1 share a digit-level ambiguity, so only they use the digit specialist (`--helper-classes 0 1`). Classes 5 and 6 have distinct outer shapes and are resolved by Stage 1.

---

## 📊 Dataset and EDA

The data is organised as 30-frame **tracks**: one physical sign filmed as it is approached. File names follow `<class5d>_<track5d>_<frame5d>.png`.

| Class                         |    Frames | Physical signs | Share |
| ----------------------------- | --------: | -------------: | ----: |
| 0 Speed 20                    |       210 |              7 |  3.0% |
| 1 Speed 30                    |     2,220 |             74 | 31.9% |
| 2 No heavy trucks             |     2,010 |             67 | 28.9% |
| 3 Priority                    |     1,320 |             44 | 19.0% |
| 4 Go straight                 |     1,200 |             40 | 17.2% |
| **Total (5-class benchmark)** | **6,960** |        **232** |  100% |

Three findings shaped the whole design:

1. **Extreme imbalance.** Class 0 is 10.57x smaller than class 1, and the two differ by one digit.
2. **Wild resolution.** 25x25 to 216x203 px (median 44x44), aspect 0.62 to 1.36. Naive resizing turns circles into ellipses and skews HOG angles, so we letterbox.
3. **Stacked degradations.** Glare, occlusion and rain overlap, so the order of removal matters.

<div align="center">
<img src="assets/figures/eda_overview.png" alt="Class imbalance, resolution spread, and leakage schematic" width="92%"/>
<br/><sub>Class imbalance, native resolution, and why random frame splits leak.</sub>
</div>

<div align="center">
<img src="assets/figures/degradation_samples.png" alt="Representative degraded samples" width="92%"/>
<br/><sub>Real degradations: glare, localized lobes, dark occlusion, soft shadow, rain, low light, radial flare, clean.</sub>
</div>

### Leakage-free validation (the most important methodological choice)

Neighbouring frames of one track are near-duplicates. A random frame split puts them in both train and test, and classical descriptors memorise backgrounds, which gives a fake >99.8% score.

**We split by track:** `track_id % 4 == 3` is held out (56 tracks, 1,680 frames) and `!= 3` is used for training (176 tracks). Every learned part (KMeans vocabulary, scaler, classifiers) is fit on training tracks only.

---

## 🏗️ System architecture

```mermaid
flowchart LR
    A["Raw crop<br/>25 to 216 px"] --> B["Part A<br/>8-stage gated cleaning"]
    B --> C["64x64 cleaned image<br/>+ stage trace"]
    C --> D["Part B<br/>7 views, 8,132 numbers"]
    D --> E["Stage 1<br/>HGB + Logistic Regression"]
    E --> F{"Top class<br/>is 0 or 1?"}
    F -- yes --> G["Stage 2<br/>digit specialist"]
    F -- no --> H["7 class probabilities"]
    G --> H
    H --> I{"Glare or rain<br/>was removed?"}
    I -- yes --> J["Dual-view fusion<br/>raw crop, stages 4-8"]
    I -- no --> K["Predicted class"]
    J --> K
```

### Training versus prediction

<div align="center">
<img src="assets/diagrams/training_vs_prediction.svg" alt="Training versus prediction" width="100%"/>
</div>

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

**Key point:** the model learns only from _cleaned_ images. The raw-view fusion exists only at prediction time (only its two weights are stored in the bundle).

---

## 🧼 The restoration pipeline

`SignCleaningPipeline` (`modules/pipeline.py`) runs 8 conditional stages. Each stage first **detects** its problem and **bypasses** images that do not have it, so clean pixels are untouched (bit-exact) and the average cost stays low.

| #   | Stage         | Fixes                      | Technique                                                          | Fires | Cost when fired |
| --- | ------------- | -------------------------- | ------------------------------------------------------------------ | ----: | --------------: |
| 1   | Glare         | veil, lobes, flares        | iterative peeling + hue-preserving gamma 1.6 on LAB L\*            | 15.1% |         40.1 ms |
| 2   | Occlusion     | dark polygons, soft shadow | log-domain Neumann Poisson solver + C1 shoulder unblend            | 30.0% |          5.7 ms |
| 3   | Rain          | slanted streaks            | sub-pixel directional ridges, hysteresis mask, Telea + subtraction | 17.9% |         13.4 ms |
| 4   | White balance | colour cast                | bounded grey-world on near-neutral pixels                          | 16.0% |          0.6 ms |
| 5   | Gamma lift    | under-exposure             | analytic inverse gamma on L\*                                      | 21.4% |          0.3 ms |
| 6   | Contrast      | flat dynamic range         | capped global CLHE on L\*                                          | 18.4% |          0.1 ms |
| 7   | Sharpen       | soft edges                 | Laplacian-gated unsharp mask with deadzone                         | 20.4% |          0.1 ms |
| 8   | Letterbox     | any size or aspect         | scale to fit, pad to 64x64 with `BORDER_REPLICATE`                 | 99.8% |         <0.1 ms |

### Why this order?

Corruptions do not commute. Glare is an additive veil over everything and can hide shadow edges, so it is removed first. Occlusion is solved next on a glare-free image. Rain streaks can only be isolated once veils and occluders are gone. Global photometric stages (4 to 6) run on artifact-free pixels so a glare spot cannot bias the histogram. Sharpening follows inpainting, and letterboxing is last so every stage works at full native resolution.

**Raw cross-check gates:** when glare or occlusion was removed, rain is only treated if rain is also detected on the _raw_ input. This removed 84 false rain triggers caused by 1 px seams.

### Stage 1 - Glare (image-formation model)

Glare is modelled as an additive veil with opacity $\alpha$:

$$u = (1-\alpha)\,r + \alpha \quad\Longrightarrow\quad r_{\text{lin}} = \frac{u-\alpha}{1-\alpha}$$

Naive inversion clips dark digit strokes ($u<\alpha$) to zero and destroys the gradients that HOG needs. We use a **C1-continuous smooth-toe** (value and slope match at the join $u_0=\alpha+t$):

$$y(u)=\begin{cases}\dfrac{u-\alpha}{1-\alpha}, & u\ge u_0\\[2mm] y_0\left(\dfrac{u}{u_0}\right)^{p}, & u<u_0\end{cases}$$

Lightness is then lifted with an anchored iterative gamma in **CIE LAB L\*** so red rings stay red:

$$I_{k+1}=255\left(\frac{\operatorname{clip}(I_k+B_k,\,0,\,254)}{255}\right)^{1.6},\qquad B_k=\max\bigl(0,\;240-P_{92}(I_k)\bigr)$$

Detection uses three physical cues (dark-channel veil, achromatic lobe, monotonic radial flare) plus a guard that stops the detector from attacking clean, centred, bright signs.

<div align="center">
<img src="assets/figures/glare_stage.png" alt="Glare removal, phase by phase" width="85%"/>
</div>

### Stage 2 - Occlusion (log-domain Poisson)

Occluders are **multiplicative** attenuations with a shared transmission $\tau\in[0.18,0.55]$, measured on 1,691 occluded frames against clean neighbouring frames:

$$I_{\text{obs}}=\tau\,I_{\text{true}}\quad\Longrightarrow\quad \ln I_{\text{obs}}=\ln\tau+\ln I_{\text{true}}$$

In the log domain a shadow is an **additive, achromatic step** that is identical in B, G and R and orthogonal to painted colour edges. We integrate the sharp log-edge field by solving a Poisson equation with zero-flux (Neumann) borders in $O(N\log N)$ using a mirror-symmetric FFT:

$$\nabla^{2}\varphi=\operatorname{div}(g_x,g_y),\qquad \frac{\partial\varphi}{\partial n}=0$$

The potential is $\varphi\approx\ln\tau$ inside the polygon and $\approx 0$ outside, which recovers the mask (median IoU 0.965) and the transmission (mean error 0.0065). Pixels are then unblended with a C1 smooth shoulder so highlights roll into 255 instead of clipping.

Measured on synthetic ground truth: **+16.3 dB PSNR** over raw on single polygons (21.03 to 37.31 dB), and occluded-sign classification errors drop 58% (5.78% to 2.41%).

<div align="center">
<img src="assets/figures/occlusion_stage.png" alt="Occlusion removal, stage by stage" width="85%"/>
</div>

### Stage 3 - Rain

Rain is modelled as ambient darkening plus slanted, blurred bright ridges:

$$I_{\text{obs}}=k\,I_{\text{true}}+R_\theta(x,y)\,[1,1,1]$$

The hazards are bright sign interiors, vertical digit strokes that mimic vertical rain, and leftover occlusion seams. The module answers them with geodesic white-plateau protection, sub-pixel directional ridge scoring on a bank of tangent kernels, an anisotropy test, and hybrid Telea inpainting with physical subtraction inside the sign disc so digit curves stay sharp.

<div align="center">
<img src="assets/figures/rain_stage.png" alt="Rain removal progression" width="85%"/>
</div>

### Stages 4 to 8 - Photometric clean-up

| Stage         | Formula or rule                                                                                                                                               |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| White balance | $g_c=\operatorname{clip}\bigl(1+0.75(\text{raw}_c-1),\,0.75,\,1.35\bigr)$ using only mid-luma, near-neutral pixels, so red and blue signs are not "corrected" |
| Gamma lift    | $g=\operatorname{clip}\bigl(\ln 0.32/\ln(\text{med}_L),\,0.55,\,1\bigr)$, $L_{\text{out}}=L^{g}$                                                              |
| Contrast      | global CLHE (`clipLimit=2`, one tile), $\lvert\Delta L\rvert\le 20$, blend 0.65. Tiled CLAHE made blotchy halos on 32 to 48 px signs                          |
| Sharpen       | $w=\operatorname{clip}\bigl((\lvert d\rvert-3)/3,0,1\bigr)$, $\Delta L=\operatorname{clip}(0.55\,d\,w,-18,18)$ so flat areas get no noise                     |
| Letterbox     | $s=64/\max(H,W)$, `INTER_AREA` down, `INTER_CUBIC` up, `BORDER_REPLICATE` pad                                                                                 |

<div align="center">
<img src="assets/figures/stages_4_to_8.png" alt="Stages 4 to 8 before and after" width="85%"/>
</div>

---

## 🧩 Feature engineering

No single descriptor captures outer shape, local texture, glare-proof colour and fine digit strokes together, so a deterministic 8,132-dimensional vector is built from **7 complementary views** of the 64x64 image in 3.0 ms.

| View            |  Dims | Input                                                                        | Captures                                  |
| --------------- | ----: | ---------------------------------------------------------------------------- | ----------------------------------------- |
| `hog`           | 1,764 | full image, BGR (max-gradient channel)                                       | outer geometry: circle, triangle, octagon |
| `hog_center`    | 1,764 | fixed inner 48x48 crop                                                       | inner symbol: digits, arrow, truck        |
| `rootsift128`   |   128 | grey keypoints, K=128 visual words                                           | local structure (Hellinger kernel)        |
| `digit01`       | 2,456 | fixed left-digit boxes: fine HOG, signed HOG, riu2 LBP, Otsu ink projections | "2" vs "3" stroke shape and polarity      |
| `color_spatial` |   232 | LAB + opponent colours by zone and ring                                      | red vs blue, robust to glare and rain     |
| `center_robust` |   968 | centre crop: LBP, signed HOG, chromatic HOG                                  | symbol under streaks and washout          |
| `digit01_w2`    |   820 | CLAHE'd left digit: HOG, Gabor bank, diagonal projections                    | digits when blurry or faint               |

**Why HOG on BGR?** Each pixel uses the channel with the strongest gradient, so a red ring on a white background keeps a strong edge even when grey-level contrast is weak.

**Why fixed crops instead of Hough circles?** Hough localisation jittered frame to frame and missed about 2% of circles. Worse, mixing cropped and uncropped domains in Stage 1 made accuracy collapse to 90.95% (125 class-1 signs sent to class 2, because the model learned "red border means class 2"). Fixed, deterministic ROIs removed both problems. The trade-off is that they assume a centred, letterboxed sign.

<div align="center">
<img src="assets/figures/feature_views.png" alt="Feature views on class 0 vs class 1" width="85%"/>
</div>

---

## 🤖 The classification model

<div align="center">
<img src="assets/diagrams/ensemble_model.svg" alt="Two-level calibrated ensemble" width="100%"/>
</div>

### Stage 1: two different learners, fused in log-probability space

| Learner                                                 | Inputs                  | Why                                                          |
| ------------------------------------------------------- | ----------------------- | ------------------------------------------------------------ |
| **HistGradientBoosting** (300 trees, lr 0.07, 128 bins) | 3,092 dims              | captures "if this AND that" interactions, trains fast on CPU |
| **Logistic Regression** (C = 5)                         | 7,636 dims, per-view L2 | cosine-like linear boundary, stable on faint or noisy inputs |

Both use `class_weight="balanced"`. Trees are over-confident, so HGB probabilities are softened with a temperature $T=1.5$, then fused geometrically:

$$P_{S1}(c)\;\propto\;\Bigl(P_{\text{HGB}}(c)^{1/T}\Bigr)^{0.40}\cdot P_{\text{LR}}(c)^{0.60}$$

Multiplying acts like an AND: if either model strongly rejects a class, the blend does too.

### Stage 2: digit specialist for look-alike classes

If the Stage 1 winner is in the helper set $H=\{0,1\}$, a second model that sees **only the left digit** (60% HGB + 40% LR) re-splits the probability **without changing the total**:

$$M=\sum_{c\in H}P_{S1}(c),\qquad P_{\text{final}}(c)=\begin{cases}M\cdot P_{\text{help}}(c), & c\in H\\ P_{S1}(c), & c\notin H\end{cases}$$

_Example:_ Stage 1 says 0.45 vs 0.40 (mass 0.85). The specialist says 80/20, so the result is 0.68 vs 0.17 and all other classes are untouched.

### Dual-view fusion (prediction only)

If glare or rain was removed, the raw crop is passed through stages 4 to 8 only and scored by the same model; the two probability sets are blended:

$$P_{\text{final}}(c)\propto P_{\text{clean}}(c)^{1-w}\cdot P_{\text{raw}}(c)^{w},\qquad w=\begin{cases}0.40&\text{glare}\\0.35&\text{rain only}\end{cases}$$

The intent is a safety net for thin strokes that aggressive unblending or inpainting may erase. See [Limitations](#-limitations): this component's isolated benefit is not separately ablated.

### Training workflow: clean, then augment, then clean again

```mermaid
flowchart LR
    A["6,960 real frames"] --> B["Clean all with the pipeline"]
    B --> C["Synthesize physical degradations<br/>clean / occlusion / glare / rain"]
    C --> D["53,940 balanced images<br/>Class 0 x64, others x6"]
    D --> E["Clean again in train.py"]
    E --> F["Fit on tracks with id%4 != 3"]
    F --> G["Refit on all tracks for the final bundle"]
```

1. **Restore all real tracks first** to get a clean canonical base.
2. **Synthesize physically matched degradations** (analytical glare, rain, occlusion models) from that base. Class 0 is oversampled 64x and the others 6x, giving 53,940 images. **No geometric warp or jitter**, because the fixed crops need a centred sign.
3. **Clean again during training**, so the model learns the real _output_ distribution of the cleaner, small residual artefacts included, instead of idealised templates.

---

## 📈 Results

All numbers below are from the **5-class benchmark on 1,680 frames of unseen physical signs** (`track_id % 4 == 3`), fitted only on the other tracks.

| Metric               |                                            Value |
| -------------------- | -----------------------------------------------: |
| Accuracy             |                                       **99.64%** |
| Weighted F1          |                                       **99.64%** |
| Macro F1             |                                       **97.88%** |
| Class 0 (20 km/h) F1 |                   **90.00%** (27 of 30 recalled) |
| Total errors         |              **6 / 1,680** (19 for the v1 model) |
| End-to-end latency   | **25.57 ms / image**, single CPU core (39 img/s) |
| Model file           |                                     **5.80 MiB** |

### Per-class performance

| Class             |    F1 |    Recall |
| ----------------- | ----: | --------: |
| 0 Speed 20        | 0.900 |   27 / 30 |
| 1 Speed 30        | 0.995 | 537 / 540 |
| 2 No heavy trucks | 1.000 | 480 / 480 |
| 3 Priority        | 0.999 | 330 / 330 |
| 4 Go straight     | 1.000 | 300 / 300 |

<div align="center">
<img src="assets/figures/final_confusion.png" alt="Final confusion matrix and per-class F1" width="85%"/>
</div>

### Robustness by degradation (11,820 unseen-track augmented frames)

| Subset    | v1 (4 views) | v2 (7 views + dual-view) |       Gain |
| --------- | -----------: | -----------------------: | ---------: |
| Clean     |       0.9928 |                   0.9945 |     +0.17% |
| Occlusion |       0.9880 |                   0.9890 |     +0.10% |
| **Glare** |       0.9647 |               **0.9839** | **+1.92%** |
| **Rain**  |       0.9578 |               **0.9780** | **+2.02%** |
| All       |       0.9739 |                   0.9855 |     +1.16% |

<div align="center">
<img src="assets/figures/ablation_gains.png" alt="Per-degradation gains and error reduction" width="85%"/>
</div>

### How the benchmark progressed (unseen tracks, n = 1,680)

| System                                              |   Accuracy |   Macro F1 | Class 0 F1 |
| --------------------------------------------------- | ---------: | ---------: | ---------: |
| SVM [hog+hsv], raw                                  |     0.9768 |     0.8877 |     0.5000 |
| HGB [hog+sift], all 8 stages                        |     0.9827 |     0.9469 |     0.7843 |
| HGB with Hough crop (mixed-domain collapse)         |     0.9095 |     0.8703 |     0.6383 |
| Production v1 ensemble (4 views)                    |     0.9905 |     0.9763 |     0.9091 |
| v2 on the un-augmented training set                 |     0.9940 |     0.9690 |     0.8571 |
| **v2 ensemble (7 views, clean-augment, dual-view)** | **0.9964** | **0.9788** | **0.9000** |

### Latency budget (single core)

| Component             | ms / image | Share |
| --------------------- | ---------: | ----: |
| 8-stage cleaning      |      20.76 | 81.2% |
| 7-view features       |       3.00 | 11.7% |
| Ensemble              |       0.51 |  2.0% |
| Dual-view (amortised) |       1.30 |  5.1% |
| **Total**             |  **25.57** |  100% |

> Timings come from the authors' machine (CPU model not recorded). Ratios transfer across machines; absolute milliseconds do not.

### 7-class extension (Stop and Uneven road)

The pipeline, features and `predict.py` are unchanged for classes 5 and 6. Adding them needs data in the same track format, new oversampling multipliers, and a full retrain so the RootSIFT vocabulary and both classifiers refit on 7 classes.

<!-- Add your held-out 7-class results here, for example:
| Metric | Value |
|---|---:|
| Accuracy | xx.xx% |
| Macro F1 | xx.xx% |
| Class 5 (Stop) F1 | x.xxx |
| Class 6 (Uneven road) F1 | x.xxx |
-->

---

## 🧠 Design decisions that mattered

Every change was judged by **unseen-track downstream F1**, never by pixel error or by how nice the picture looked.

<div align="center">
<img src="assets/figures/mae_vs_f1.png" alt="Lower pixel error did not mean better F1" width="85%"/>
</div>

| Decision                                         | Outcome                 | Why                                                                                     |
| ------------------------------------------------ | ----------------------- | --------------------------------------------------------------------------------------- |
| Split by **track**, not frame                    | Adopted                 | random split gave a fake >99.8%                                                         |
| Reverse physical order of stages                 | Adopted                 | corruptions do not commute                                                              |
| Hough circle crop then classify                  | **Rejected**            | jitter, 2% misses, and a domain-mismatch collapse to 90.95%                             |
| Fixed deterministic ROIs                         | Adopted                 | zero dropouts, zero jitter                                                              |
| Rain 1/0.85 gain compensation                    | **Rejected**            | pixel error -54% but macro F1 -2.4% and class 0 F1 -11.1% (HOG already scale-invariant) |
| Soft glare-veil detector (dark channel p5 >= 25) | **Rejected**            | 20% to 58% false positives on clean signs                                               |
| Glare gamma 2.2 then **1.6**, despike off        | Adopted                 | despiking smeared thin strokes on crops of 40 px or less                                |
| Unconditional radial peeling on unflagged frames | **Rejected**            | 8.8% of clean signs modified                                                            |
| Blindly blocking near-vertical rain              | **Rejected**            | lost true vertical rain; replaced by 2-degree refinement and an anisotropy guard        |
| Tiled CLAHE                                      | Replaced by global CLHE | blotchy halos on small signs                                                            |
| Digit specialist for 0 vs 1 only                 | Adopted                 | targeted fix for the hardest pair                                                       |
| Nystroem RBF third learner                       | **Rejected**            | no gain, bundle size 5.24 to 11.97 MB                                                   |
| SURF, RIFT, advanced SIFT/VLAD                   | Omitted                 | signs are upright; redundant or slower                                                  |

---

## ⚠️ Limitations

Being explicit about these is part of doing the evaluation honestly.

- **Test-set reuse.** Design choices and constants (gamma 1.6, T = 1.5, blend weights) were tuned while watching the same held-out tracks, so 99.64% is likely slightly optimistic. A fresh untouched set is the real check.
- **Tiny rare class.** Class 0 has 7 physical signs, so the held-out part is a single sign (30 frames). One image moves its F1 noticeably.
- **Dual-view is not ablated alone.** It was introduced together with other changes (11 to 9 errors with the calibrated ensemble). The raw view is also out-of-distribution for a model trained on cleaned images. Test with `--no-dual-view` before relying on it.
- **Location-variant features.** Fixed crops assume a centred, letterboxed sign. Off-centre, tilted or very thin crops can land on the wrong region.
- **No reject class.** The model always outputs one of the known classes; low maximum probability is the only uncertainty signal.
- **Timing hardware.** Latency figures are from one unreported CPU.

---

## 🛠️ Installation

**Requirements:** Python 3.13, CPU only, no internet needed after install.

```bash
# 1. Clone
git clone https://github.com/Ali-Said1/Classical_CV_Sign_Detection.git
cd Classical_CV_Sign_Detection

# 2. Create and activate a virtual environment
python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. Install pinned dependencies
pip install -r requirements.txt
```

`requirements.txt` pins `numpy`, `opencv-python`, `scipy`, `scikit-learn`, `joblib` (and `matplotlib` for notebooks). The saved model was pickled with scikit-learn 1.9.1, so keep that version.

<details>
<summary><b>Troubleshooting</b></summary>

| Symptom                                             | Fix                                                                                |
| --------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `FileNotFoundError: Trained model bundle not found` | Make sure `model/model_bundle.joblib` exists, or train one (below).                |
| Warning or error loading the bundle                 | Use the pinned scikit-learn version (1.9.1) and Python 3.13.                       |
| `conda env create -f requirements.yml` fails        | The file may be saved as UTF-16. Re-save it as UTF-8, or use the venv route above. |
| `ImportError: libGL` on a server                    | Use `opencv-python-headless` instead of `opencv-python`.                           |

</details>

---

## ▶️ Usage, training and extending to new classes

### Predict

```bash
python predict.py --input-dir path/to/images --output-csv predictions.csv
```

Reads only top-level `.png` files in sorted order (skipping macOS `._*` files) and writes:

```csv
file_name,class
00001_00003_00007.png,1
00004_00010_00002.png,4
```

Run from any working directory; the script resolves its own paths.

### Train

```bash
python train.py \
  --model ensemble \
  --features hog hog_center rootsift128 digit01 color_spatial center_robust digit01_w2 \
  --root training_set_augmented \
  --output model/model_bundle.joblib \
  --workers 6
```

`--root` must contain one sub-folder per class id (`0` to `6`). The sub-folder name is the label.

| Flag                                     | Meaning                                                            |
| ---------------------------------------- | ------------------------------------------------------------------ |
| `--model`                                | classifier family (`ensemble` = HGB + LR + digit specialist)       |
| `--features`                             | which of the feature views to use                                  |
| `--stage 0..8`                           | cumulative cleaning stage to train on (default 8 = all)            |
| `--exclude-test-tracks`                  | train only on `track_id % 4 != 3` (strict unseen-track evaluation) |
| `--eval-root`                            | score the fitted bundle on a separate dataset root                 |
| `--helper-classes 0 1`                   | classes handled by the digit specialist                            |
| `--dual-view-glare` / `--dual-view-rain` | fusion weights (default 0.40 / 0.35, 0 disables)                   |
| `--no-dual-view`                         | disable dual-view fusion in the saved bundle                       |
| `--workers`                              | parallel processes for cleaning                                    |

Reproduce the leakage-free benchmark by adding `--exclude-test-tracks --eval-root "Training Set"`.

### Extend to new classes

1. Add images as 30-frame tracks named `<class5d>_<track5d>_<frame5d>.png` in a new class folder.
2. Add an oversampling multiplier for each new class so it reaches roughly 12k to 13k augmented images.
3. Keep `--helper-classes 0 1`. Only add a label to it if the new class is another two-digit speed limit.
4. Check cleaning **trigger rates** on the new classes (glare ~15%, occlusion ~30%, rain ~18%). A large jump means a false trigger.
5. Retrain. The RootSIFT vocabulary and the classifiers must be refit.

### Explore the cleaning step

Open `notebooks/cleaning_pipeline.ipynb` to step through each stage on your own images.

---

## 📺 Interactive dashboard

A Streamlit app explains the whole project interactively: EDA, a pipeline lab with live equations, the ensemble blend calculator, design-decision explorer, results, and a **live demo** that runs the real pipeline on an uploaded image.

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

Deploy it free on [Streamlit Community Cloud](https://share.streamlit.io): see [`streamlit_app/DEPLOY.md`](streamlit_app/DEPLOY.md).

---

## 🗂️ Repository structure

```text
Classical_CV_Sign_Detection/
├── predict.py                 # grading CLI: folder of PNGs -> predictions.csv
├── train.py                   # clean -> extract -> fit -> save bundle
├── modules/                   # the 8 restoration stages + SignCleaningPipeline
│   ├── glare_remover.py       #   stage 1
│   ├── occlusion_remover.py   #   stage 2 (log-Poisson)
│   ├── rain_remover.py        #   stage 3
│   ├── grey_world.py          #   stage 4
│   ├── contrast.py            #   stages 5 and 6
│   ├── sharpen.py             #   stage 7
│   ├── resizing.py            #   stage 8
│   └── pipeline.py            #   orchestration and traces
├── features/                  # hog, hog_center, rootsift, digit01, digit01_w2, color_spatial, center_robust
├── models/                    # ensemble.py (EnsembleHelperClassifier), hgb.py, svm.py, rf.py
├── runners/                   # per-stage runners and training configs
├── notebooks/                 # cleaning_pipeline.ipynb
├── model/                     # model_bundle.joblib (5.80 MiB)
├── assets/                    # diagrams (SVG) and report figures
└── streamlit_app/             # interactive dashboard
```

---

## 💼 Skills demonstrated

| Area                             | Evidence in this repo                                                                                                                                                                                   |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Image-processing foundations** | colour spaces (BGR, LAB, HSV), image-formation models, gamma and tone mapping, histogram equalisation, morphology, Poisson image editing, inpainting, sub-pixel filtering, aspect-preserving resampling |
| **Feature engineering**          | HOG (cell/block geometry), RootSIFT bag-of-visual-words, LBP riu2, Gabor banks, Otsu projections, chromatic descriptors                                                                                 |
| **Machine learning**             | gradient boosting, regularised logistic regression, probability calibration (temperature), log-probability ensembling, hierarchical specialist models, class-imbalance handling                         |
| **Experimental rigour**          | track-grouped validation to prevent leakage, ablation ladders, rejecting changes that help a proxy metric but hurt the real one                                                                         |
| **Software engineering**         | modular package, gated stages with traces, pickle-safe bundle, deterministic CLI, pinned environment, constraint-driven design (CPU, offline, latency, size)                                            |
| **Communication**                | physics-first documentation, interactive dashboard, honest limitations                                                                                                                                  |
| **Business thinking**            | cost and latency budget, explainability and auditability, rare-class risk, deployment constraints                                                                                                       |

---

## 👥 Team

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

## 📖 References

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
13. GitHub Docs, [Creating diagrams with Mermaid](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams).

---

<div align="center">
<sub>Built with OpenCV, NumPy, SciPy and scikit-learn. No neural networks were harmed. ⭐ Star the repo if it helped you.</sub>
</div>
