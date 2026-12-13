"""Page 4 — Feature Extraction (7 Views, 8,132-D + Live HOG Visualizer)."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.charts import feature_vector_chart
from components.metrics import inject_theme, render_kpi_row
from utils.data_loader import CLASS_INFO, load_sample_bgr, load_samples_manifest
from utils.image_processing import compute_all_view_norms, compute_hog_visuals, run_pipeline_stages

st.set_page_config(page_title="4. Feature Extraction", layout="wide")
inject_theme()

st.title("4. Feature Extraction (7 Views · 8,132 Dimensions)")
st.caption("How cleaned 64×64 BGR images are transformed into deterministic shape, texture, colour, and digit-stroke descriptors.")

render_kpi_row([
    ("Total Feature Dims", "8,132", "7 complementary deterministic views"),
    ("HOG (Full + Center)", "3,528", "1,764 outer shape + 1,764 inner symbol"),
    ("Digit01 + Wave 2", "3,276", "2,456 fine HOG/LBP/proj + 820 Gabor/diag"),
    ("Colour + Texture + BoVW", "1,328", "232 color_spatial + 968 center_robust + 128 RootSIFT"),
])

st.subheader("Implemented Production Views vs. Omitted Descriptors")
views_table = [
    {"View": "hog", "Dims": 1764, "ROI": "Full 64×64 BGR (max-grad channel)", "Captures": "Outer geometry: circle, triangle, octagon"},
    {"View": "hog_center", "Dims": 1764, "ROI": "Fixed inner 48×48 crop (15%–85%)", "Captures": "Inner symbol: digits, arrow, truck"},
    {"View": "rootsift128", "Dims": 128, "ROI": "Gray keypoints, K=128 KMeans BoVW", "Captures": "Local structure (L1-norm + sqrt Hellinger kernel)"},
    {"View": "digit01", "Dims": 2456, "ROI": "Fixed left-digit boxes (32×32 / 40×40)", "Captures": "Fine HOG, signed HOG, riu2 LBP, Otsu ink projections"},
    {"View": "color_spatial", "Dims": 232, "ROI": "LAB + opponent colour zones & rings", "Captures": "Red vs. blue vs. yellow under glare & rain"},
    {"View": "center_robust", "Dims": 968, "ROI": "48×48 centre crop", "Captures": "riu2 LBP, signed HOG, chromatic HOG"},
    {"View": "digit01_w2", "Dims": 820, "ROI": "CLAHE-enhanced left digit", "Captures": "HOG, Gabor filter bank, diagonal projections"},
]
st.dataframe(views_table, width="stretch", hide_index=True)

st.info(
    "**Omitted / Experimental Descriptors:** `surf.py`, `rift.py`, `advanced_sift.py` (VLAD), and standalone `hsv.py` exist in `features/` "
    "from ablation experiments but are **not** part of the final 7-view ensemble (signs are upright, making rotation-invariant RIFT/SURF redundant or slower)."
)

st.divider()
st.subheader("Deep Dive: Histogram of Oriented Gradients (HOG)")
st.markdown(
    """
    1. **Image Gradients ($G_x, G_y$):** Sobel/finite-difference derivatives are computed on each BGR channel; at every pixel, the channel with the **largest gradient magnitude** is selected so red-on-white sign borders remain strong even when grayscale contrast is flat.
    2. **Gradient Magnitude & Orientation:** $m = \\sqrt{G_x^2 + G_y^2}$, $\\theta = \\operatorname{atan2}(G_y, G_x) \\bmod 180^\\circ$ (unsigned orientation across 9 bins of $20^\\circ$).
    3. **Cell Histograms:** The 64×64 image is divided into `8×8` px cells; each pixel votes its magnitude into neighbouring orientation bins via bilinear interpolation.
    4. **Block Normalization:** Overlapping `16×16` px blocks (`2×2` cells, stride `8×8`) are L2-Hys normalized, giving $7 \\times 7 \\times 36 = 1,764$ illumination-invariant values.
    """
)

manifest = load_samples_manifest()
if manifest:
    sel = st.selectbox(
        "Inspect Live Features on Sample Image",
        options=list(range(len(manifest))),
        format_func=lambda i: f"Class {manifest[i]['cls']} ({CLASS_INFO[manifest[i]['cls']]['name']}) — {manifest[i]['tag']}",
    )
    use_cleaned = st.checkbox("Run 8-stage SignCleaningPipeline before extracting features", value=True)
    bgr = load_sample_bgr(manifest[sel]["file"])
    img_64 = run_pipeline_stages(bgr)[0] if use_cleaned else bgr

    hog_vis = compute_hog_visuals(img_64)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.image(hog_vis["rgb"], caption="64×64 Input", width="stretch")
    with c2:
        st.image(hog_vis["mag"], caption="Gradient Magnitude", width="stretch")
    with c3:
        st.image(hog_vis["orient_rgb"], caption="Gradient Orientation (HSV)", width="stretch")
    with c4:
        st.image(hog_vis["hog_canvas"], caption="HOG Cell Orientations (8×8)", width="stretch")

    st.plotly_chart(feature_vector_chart(hog_vis["vector"], "HOG 1,764-D Feature Vector Profile"), width="stretch")

    view_rows = compute_all_view_norms(img_64)
    st.subheader("Live Per-View Feature Statistics on Selected Image")
    st.dataframe(
        [{k: v for k, v in r.items() if k != "vector"} for r in view_rows],
        width="stretch",
        hide_index=True,
    )
