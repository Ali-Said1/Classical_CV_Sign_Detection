"""Page 5 — Machine Learning Architecture & Calibration."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.metrics import inject_theme, render_kpi_row
from components.pipeline_diagram import render_end_to_end_architecture
from utils.data_loader import CLASS_NAMES

st.set_page_config(page_title="5. Machine Learning", layout="wide")
inject_theme()

st.title("5. Machine Learning: Calibrated Two-Level Ensemble")
st.caption("How HistGradientBoosting, L2-normalized Logistic Regression, a {0, 1} Digit Specialist, and Dual-View Fusion combine into a 5.8 MiB CPU classifier.")

render_kpi_row([
    ("Stage 1 Learners", "HGB + LogReg", "0.40·HGB^(1/1.5) + 0.60·LR in log space"),
    ("Stage 2 Specialist", "{0, 1} Digit01", "0.60·HGB + 0.40·LR on left-digit ROI"),
    ("Dual-View Fusion", "Glare 0.40 / Rain 0.35", "Prediction-time raw Stages 4–8 safety net"),
    ("Leakage Guard", "track_id % 4 == 3", "Physical-sign split; zero frame leakage"),
])

render_end_to_end_architecture()

st.markdown("")
c1, c2 = st.columns(2)
with c1:
    st.subheader("Stage 1: Why Combine HGB and Logistic Regression?")
    st.markdown(
        """
        - **HistGradientBoostingClassifier (300 trees, lr 0.07, 128 bins, 3,092 dims):**
          Learns non-linear axis-aligned splits (*"if red ring AND bump gradient AND..."*) over `hog`, `rootsift128`, `color_spatial`, and `center_robust`. Tree probabilities are sharp/over-confident, so we soften them with temperature $T = 1.5$.
        - **Logistic Regression (`C = 5.0`, `class_weight="balanced"`, 7,636 dims):**
          Operates on per-view L2-normalized descriptors, acting like a cosine-similarity linear margin that stays smooth under noisy or faint strokes.
        - **Geometric (Log-Probability) Blending:**
          $P_{S1}(c) \\propto \\left(P_{\\text{HGB}}(c)^{1/T}\\right)^{0.40} \\cdot P_{\\text{LR}}(c)^{0.60}$. Multiplying probabilities acts like a soft **AND** gate — if either model strongly rejects a class, the ensemble suppresses it.
        """
    )

with c2:
    st.subheader("Stage 2 Specialist & Training Rigour")
    st.markdown(
        """
        - **Stage 2 (`--helper-classes 0 1`):** Triggered only when Stage 1's top prediction is `0` (`20 km/h`) or `1` (`30 km/h`). It re-allocates their combined probability mass $M = P_{S1}(0) + P_{S1}(1)$ using only `digit01` + `digit01_w2` features, leaving classes `2..6` untouched. Classes `5` (Stop) and `6` (Uneven Road) have distinct outer shapes and do **not** need Stage 2.
        - **Clean → Augment → Clean Again:** Real frames are cleaned first, physically degraded (`rain`, `glare`, `occlusion`), and cleaned *again* in `train.py` so the classifier learns the cleaner's real output distribution.
        - **Train / Val / Test Discipline:** Splitting by frame leaks neighbouring frames of the same physical sign; splitting by `track_id` ensures RootSIFT KMeans, scalers, and learners never see held-out physical signs.
        """
    )

st.divider()
st.subheader("Interactive Ensemble Log-Probability & Specialist Simulator")
sc1, sc2, sc3 = st.columns([1, 1, 1.5])
with sc1:
    hgb_p0 = st.slider("HGB P(Class 0: 20 km/h)", 0.01, 0.98, 0.55, 0.01)
    hgb_p1 = st.slider("HGB P(Class 1: 30 km/h)", 0.01, 0.98, 0.40, 0.01)
    lr_p0 = st.slider("LogReg P(Class 0: 20 km/h)", 0.01, 0.98, 0.35, 0.01)
    lr_p1 = st.slider("LogReg P(Class 1: 30 km/h)", 0.01, 0.98, 0.60, 0.01)
with sc2:
    temp = st.slider("HGB Temperature T", 1.0, 3.0, 1.5, 0.1)
    w_hgb = st.slider("Stage-1 HGB Weight", 0.0, 1.0, 0.40, 0.05)
    s2_p0 = st.slider("Stage-2 Digit01 P(Class 0 | {0,1})", 0.01, 0.99, 0.72, 0.01)

p_hgb_vec = np.array([hgb_p0, hgb_p1, max(0.01, 1.0 - hgb_p0 - hgb_p1)], dtype=np.float64)
p_hgb_vec /= p_hgb_vec.sum()
p_lr_vec = np.array([lr_p0, lr_p1, max(0.01, 1.0 - lr_p0 - lr_p1)], dtype=np.float64)
p_lr_vec /= p_lr_vec.sum()

p_hgb_t = (p_hgb_vec ** (1.0 / temp))
p_hgb_t /= p_hgb_t.sum()
log_s1 = w_hgb * np.log(p_hgb_t) + (1.0 - w_hgb) * np.log(p_lr_vec)
p_s1 = np.exp(log_s1 - log_s1.max())
p_s1 /= p_s1.sum()

p_final = p_s1.copy()
if int(np.argmax(p_s1)) in (0, 1):
    mass = p_s1[0] + p_s1[1]
    p_final[0] = mass * s2_p0
    p_final[1] = mass * (1.0 - s2_p0)

with sc3:
    labels = [CLASS_NAMES[0], CLASS_NAMES[1], "Other Classes (2..6)"]
    fig = go.Figure(
        data=[
            go.Bar(name="Stage 1 (HGB+LR)", x=labels, y=(p_s1 * 100).round(2), marker_color="#6B7F9E"),
            go.Bar(name="Final (after Stage 2)", x=labels, y=(p_final * 100).round(2), marker_color="#4A82D4"),
        ]
    )
    fig.update_layout(barmode="group", height=320, margin=dict(l=15, r=15, t=40, b=20), title="Simulated Decision Probabilities (%)")
    fig.update_yaxes(range=[0, 105])
    st.plotly_chart(fig, width="stretch")
