"""Page 1 — Problem Definition and Dataset."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.charts import class_distribution_chart
from components.image_viewer import bgr_to_rgb
from components.metrics import inject_theme, render_kpi_row
from utils.data_loader import CLASS_INFO, load_eda_summary, load_sample_bgr, load_samples_manifest

st.set_page_config(page_title="1. Problem & Dataset", layout="wide")
inject_theme()

st.title("1. Problem Definition & Dataset")
st.caption("Why real-world in-vehicle sign crops are hard, how the 7-class dataset is structured, and why track-level splitting + macro F1 are mandatory.")

eda = load_eda_summary()
manifest = load_samples_manifest()

render_kpi_row([
    ("Total Source Frames", f"{eda.get('total_images', 8130):,}", "Across 7 traffic sign classes (0..6)"),
    ("Physical Sign Tracks", f"{eda.get('total_tracks', 271)}", "30 frames per physical approach track"),
    ("Class Imbalance", "10.57×", "Class 1 (2,220) vs. Class 0 (210)"),
    ("Resolution Range", "25–216 px", "Median ~44×44 px, aspect 0.62–1.36"),
])

st.plotly_chart(class_distribution_chart(CLASS_INFO), width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Why Traffic Sign Recognition Is Challenging")
    st.markdown(
        """
        - **Stacked Environmental Degradations:** Glare (`15.1%`), dark polygon occlusion (`30.0%`), rain streaks (`17.9%`), colour casts (`16.0%`), and under-exposure (`21.4%`) frequently co-occur on the same crop.
        - **Scale & Aspect Variations:** Native crops span `25×25` to `216×203` px. Naive square resizing warps circular rings into ellipses and distorts HOG gradient orientations.
        - **Look-Alike Rare Class:** `Speed Limit 20` (Class `0`, 7 tracks) and `Speed Limit 30` (Class `1`, 74 tracks) share identical red rings and white backgrounds — differing only in the left digit (`2` vs `3`).
        """
    )

with c2:
    st.subheader("Why Accuracy Alone Fails & Why Track Splits Matter")
    st.markdown(
        """
        - **Accuracy Hides Rare-Class Failure:** Because Class `0` is only `2.6%` of the 7-class dataset (`3.0%` of 5-class), a model that completely fails on `20 km/h` can still score `97%+` accuracy. **Macro F1** weights every class equally regardless of frequency.
        - **Preventing Frame-Level Leakage:** Each physical sign is filmed as a 30-frame track (`<class5d>_<track5d>_<frame5d>.png`). Random frame splits put near-identical consecutive frames into both train and test (inflating scores to a fake `>99.8%`). Splitting strictly by `track_id % 4 == 3` evaluates on **unseen physical signs**.
        """
    )

st.divider()
st.subheader("Representative Sample Gallery by Class")
selected_cls = st.selectbox(
    "Filter Class",
    options=sorted(CLASS_INFO.keys()),
    format_func=lambda c: f"Class {c}: {CLASS_INFO[c]['name']} ({CLASS_INFO[c]['shape']})",
)

cls_samples = [m for m in manifest if m["cls"] == selected_cls]
st.info(f"**Class {selected_cls} — {CLASS_INFO[selected_cls]['name']}:** {CLASS_INFO[selected_cls]['notes']}")

if cls_samples:
    cols = st.columns(len(cls_samples))
    for col, item in zip(cols, cls_samples):
        with col:
            rgb = bgr_to_rgb(load_sample_bgr(item["file"]))
            st.image(rgb, caption=f"{item['tag']} ({item['w']}×{item['h']})", width="stretch")
