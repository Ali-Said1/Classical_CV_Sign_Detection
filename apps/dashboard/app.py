"""Streamlit Dashboard Entry Point — Classical CV Traffic Sign Restoration & Recognition."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.metrics import inject_theme, render_kpi_row
from components.pipeline_diagram import render_end_to_end_architecture
from utils.data_loader import BENCHMARK_5CLS, BENCHMARK_7CLS, CLASS_INFO

st.set_page_config(
    page_title="Classical CV Traffic Sign Recognition",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()

st.title("Classical CV Traffic-Sign Restoration & Recognition")
st.caption(
    "An 8-stage physics-ordered image-restoration pipeline and 8,132-D two-level classical ML ensemble "
    "for 7 traffic sign classes under glare, occlusion, rain, blur, and low light — zero neural networks, CPU-only, deterministic."
)

render_kpi_row([
    ("5-Class Unseen Acc", f"{BENCHMARK_5CLS['accuracy']*100:.2f}%", "1,680 unseen-track frames (6 errors)"),
    ("7-Class Unseen Acc", f"{BENCHMARK_7CLS['training_set_unseen']['accuracy']*100:.2f}%", "1,950 unseen-track frames (0..6)"),
    ("7-Class Extracted Acc", f"{BENCHMARK_7CLS['extracted_classes']['accuracy']*100:.2f}%", "2,640 clean test frames (19 errors)"),
    ("Single-Core Latency", f"{BENCHMARK_5CLS['latency_ms']:.2f} ms", f"39 img/s · {BENCHMARK_5CLS['bundle_mib']:.2f} MiB bundle"),
])

st.subheader("System Architecture")
render_end_to_end_architecture()

st.markdown("")
col_left, col_right = st.columns([1.25, 1.0])

with col_left:
    st.subheader("The 7 Traffic Sign Classes")
    rows = []
    for cid, info in CLASS_INFO.items():
        rows.append({
            "ID": cid,
            "Class": info["name"],
            "Geometry / Colour": info["shape"],
            "Source Frames": info["source_imgs"],
            "Tracks": info["tracks"],
            "Aug Copies": f"{info['aug_copies']}x",
        })
    st.dataframe(rows, width="stretch", hide_index=True)

with col_right:
    st.subheader("Business & Engineering Perspective")
    st.markdown(
        """
        **Where this pipeline applies:**
        - **Driver Assistance (ADAS) & Fleet Dashcams:** Auditable, deterministic sign reading on low-power edge CPUs without GPU overhead.
        - **Road-Asset Inventory & Monitoring:** Flagging occluded, glare-washed, or damaged signage via explicit per-stage traces.
        - **Robotics & Perception Research:** Physics-first restoration baseline showing how environmental degradation → visual uncertainty → restoration → feature representation → calibrated decision reliability.

        **Honest Scope & Limitations:**
        - Designed for **already-cropped sign ROIs** (`25–216 px`), not full-frame real-time object detection.
        - Fixed feature crops assume a roughly centred, letterboxed sign and have no explicit reject/unknown class.
        - Not production autonomous-driving software; requires temporal multi-frame tracking and a detector front-end for real-world deployment.
        """
    )

