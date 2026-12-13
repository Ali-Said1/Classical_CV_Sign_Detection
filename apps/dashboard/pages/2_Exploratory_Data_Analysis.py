"""Page 2 — Exploratory Data Analysis."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.charts import eda_histogram, eda_scatter, trigger_rates_chart
from components.image_viewer import bgr_to_rgb
from components.metrics import inject_theme, render_stage_badge
from utils.data_loader import CLASS_INFO, load_eda_summary, load_sample_bgr, load_samples_manifest
from utils.image_processing import compute_quality_metrics

st.set_page_config(page_title="2. Exploratory Data Analysis", layout="wide")
inject_theme()

st.title("2. Exploratory Data Analysis (EDA)")
st.caption("Measured image quality statistics, resolution spread, degradation trigger rates, and mathematical intuition behind blur & noise metrics.")

eda = load_eda_summary()
manifest = load_samples_manifest()
points = eda.get("eda_points", [])

if eda:
    st.plotly_chart(trigger_rates_chart(eda.get("overall_trigger_rates", {})), width="stretch")

if points:
    cls_filter = st.multiselect(
        "Filter Classes in Distributions",
        options=sorted(CLASS_INFO.keys()),
        default=sorted(CLASS_INFO.keys()),
        format_func=lambda c: f"{c}: {CLASS_INFO[c]['name']}",
    )
    filtered = [p for p in points if p["cls"] in cls_filter] if cls_filter else points

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(eda_histogram(filtered, "brightness", "Mean Gray Brightness (0–255)"), width="stretch")
        st.plotly_chart(eda_histogram(filtered, "blur_lap", "Blur Score (Laplacian Variance)"), width="stretch")
    with col2:
        st.plotly_chart(eda_histogram(filtered, "contrast", "Contrast (Gray Std Dev)"), width="stretch")
        st.plotly_chart(eda_scatter(filtered, "w", "h", "Width (px)", "Height (px)"), width="stretch")

st.divider()
st.subheader("Mathematical Intuition: Image Quality Metrics")
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        """
        **Blur via Laplacian Variance**
        - $\\nabla^2 I = \\frac{\\partial^2 I}{\\partial x^2} + \\frac{\\partial^2 I}{\\partial y^2}$ measures second-order spatial intensity curvature.
        - Sharp sign borders and digit edges produce high positive/negative responses, giving large $\\operatorname{Var}(\\nabla^2 I)$.
        - **Limitation:** High-frequency sensor noise or rain streaks can artificially inflate Laplacian variance even on a blurry sign.
        """
    )
with m2:
    st.markdown(
        """
        **Noise via High-Pass MAD**
        - Convolving grayscale with the 3×3 zero-mean Laplacian kernel $[[1,-2,1],[-2,4,-2],[1,-2,1]]$ isolates pixel-scale noise.
        - Median Absolute Deviation ($1.4826 \\cdot \\text{median}|r|/6$) estimates Gaussian noise $\\sigma$ robustly without being skewed by strong sign edges.
        - **Limitation:** Tiny 25×25 crops have fewer flat background pixels, slightly overestimating $\\sigma$.
        """
    )
with m3:
    st.markdown(
        """
        **Brightness & Contrast**
        - Measured via grayscale mean, CIE LAB $L^*$ mean ($0\\text{–}100$), and grayscale standard deviation.
        - Glare raises mean brightness while *reducing* local digit contrast; dark occlusion lowers mean brightness while creating sharp artificial edges.
        """
    )

st.divider()
st.subheader("Interactive Sample Inspector")
if manifest:
    idx = st.selectbox(
        "Select a curated sample image",
        options=list(range(len(manifest))),
        format_func=lambda i: f"Class {manifest[i]['cls']} ({CLASS_INFO[manifest[i]['cls']]['name']}) — {manifest[i]['tag']} [{manifest[i]['file']}]",
    )
    item = manifest[idx]
    bgr = load_sample_bgr(item["file"])
    qm = compute_quality_metrics(bgr)

    ic1, ic2 = st.columns([1, 2])
    with ic1:
        st.image(bgr_to_rgb(bgr), caption=f"{item['file']} ({int(qm['width'])}×{int(qm['height'])})", width="stretch")
    with ic2:
        st.json({
            "brightness_gray": qm["brightness_gray"],
            "l_star_mean": qm["l_star_mean"],
            "contrast_std": qm["contrast_std"],
            "blur_laplacian_var": qm["blur_laplacian_var"],
            "noise_mad": qm["noise_mad"],
            "rgb_channel_means": [qm["r_mean"], qm["g_mean"], qm["b_mean"]],
        })
        badges = " ".join(
            f"<b>{k}</b>: {render_stage_badge(bool(v))}"
            for k, v in item["triggers"].items()
            if k != "resize"
        )
        st.markdown(f"<div style='line-height:2.2;'>{badges}</div>", unsafe_allow_html=True)
