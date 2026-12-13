"""Page 3 — Interactive 8-Stage Image Processing Pipeline Laboratory."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.image_viewer import bgr_to_rgb, render_side_by_side, render_stage_strip
from components.metrics import inject_theme, render_stage_badge
from components.pipeline_diagram import render_pipeline_stepper_diagram
from utils.data_loader import CLASS_INFO, STAGE_DESCRIPTIONS, load_sample_bgr, load_samples_manifest
from utils.image_processing import compute_gray_world_comparison, run_pipeline_stages

st.set_page_config(page_title="3. Image Processing Pipeline", layout="wide")
inject_theme()

st.title("3. Image Processing Pipeline Laboratory")
st.caption("Step an image interactively through all 8 physics-ordered stages of SignCleaningPipeline, inspect gate triggers, and compare before/after effects.")

manifest = load_samples_manifest()
if not manifest:
    st.error("No sample images found in apps/dashboard/assets/samples/.")
    st.stop()

# Sample selector + stage toggles in sidebar
with st.sidebar:
    st.header("Pipeline Controls")
    sample_idx = st.selectbox(
        "Choose Sample Image",
        options=list(range(len(manifest))),
        index=0,
        format_func=lambda i: f"C{manifest[i]['cls']} · {manifest[i]['tag']} ({manifest[i]['file'].split('/')[1]})",
    )
    st.subheader("Stage Gates (On / Off)")
    en_glare = st.checkbox("1. Glare Removal", value=True)
    en_occ = st.checkbox("2. Occlusion Removal", value=True)
    en_rain = st.checkbox("3. Rain Removal", value=True)
    en_wb = st.checkbox("4. White Balance", value=True)
    en_gamma = st.checkbox("5. Gamma Lift", value=True)
    en_contrast = st.checkbox("6. Global CLHE", value=True)
    en_sharpen = st.checkbox("7. Conditional Sharpen", value=True)
    en_resize = st.checkbox("8. 64×64 Letterbox", value=True)

item = manifest[sample_idx]
bgr = load_sample_bgr(item["file"])

final_bgr, stages_rgb, titles, trace = run_pipeline_stages(
    bgr,
    enable_glare=en_glare,
    enable_occlusion=en_occ,
    enable_rain=en_rain,
    enable_white_balance=en_wb,
    enable_gamma=en_gamma,
    enable_contrast=en_contrast,
    enable_sharpen=en_sharpen,
    enable_resize=en_resize,
)

if "pipe_step" not in st.session_state:
    st.session_state.pipe_step = 0
st.session_state.pipe_step = max(0, min(st.session_state.pipe_step, len(stages_rgb) - 1))

# Interactive Stepper ("Click Next to move the image through the pipeline")
c_prev, c_jump, c_next = st.columns([1, 3, 1])
with c_prev:
    if st.button("Previous Stage", width="stretch", disabled=st.session_state.pipe_step <= 0):
        st.session_state.pipe_step -= 1
with c_jump:
    chosen = st.select_slider(
        "Jump to Pipeline Stage",
        options=list(range(len(titles))),
        value=st.session_state.pipe_step,
        format_func=lambda i: titles[i],
        label_visibility="collapsed",
    )
    if chosen != st.session_state.pipe_step:
        st.session_state.pipe_step = chosen
with c_next:
    if st.button("Next Stage", width="stretch", disabled=st.session_state.pipe_step >= len(stages_rgb) - 1):
        st.session_state.pipe_step += 1

step = st.session_state.pipe_step
render_pipeline_stepper_diagram(titles, step)

stage_keys_order = [None, "glare", "occlusion", "rain", "white_balance", "gamma", "contrast", "sharpen", "resize"]
cur_key = stage_keys_order[step]
cur_desc = STAGE_DESCRIPTIONS[step]

if cur_key is not None and cur_key in trace:
    tr = trace[cur_key]
    badge = render_stage_badge(tr["triggered"], tr["enabled"])
    st.markdown(
        f"### {cur_desc['title']} &nbsp; {badge} &nbsp; <span style='font-size:0.85rem;opacity:0.75;'>({tr['elapsed_ms']:.2f} ms)</span>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(f"### {cur_desc['title']}")

render_side_by_side(
    stages_rgb[0],
    stages_rgb[step],
    left_caption=f"0. Raw Input (Class {item['cls']}: {CLASS_INFO[item['cls']]['name']}, {item['w']}×{item['h']})",
    right_caption=f"Active Output: {titles[step]}",
)

d1, d2 = st.columns(2)
with d1:
    st.markdown(
        f"""
        - **Problem Solved:** {cur_desc['problem']}
        - **Algorithm:** {cur_desc['concept']}
        """
    )
with d2:
    st.markdown(
        f"""
        - **Mathematical Intuition:** {cur_desc['intuition']}
        - **Limitation:** {cur_desc['limitation']}
        """
    )

with st.expander("View All 9 Stage Thumbnails + Full Diagnostic Trace", expanded=False):
    render_stage_strip(stages_rgb, titles, step)
    st.json(trace)

st.divider()
st.subheader("Live Case Study: Bounded Gray World Colour Correction")
gw = compute_gray_world_comparison(bgr)
g1, g2, g3 = st.columns([1, 1, 1.3])
with g1:
    st.image(bgr_to_rgb(bgr), caption="Before White Balance", width="stretch")
with g2:
    st.image(gw["wb_rgb"], caption="After Bounded Gray World", width="stretch")
with g3:
    st.markdown(
        f"""
        **RGB Channel Means (Before → After):**
        - **R:** `{gw['before_rgb'][0]}` → `{gw['after_rgb'][0]}`
        - **G:** `{gw['before_rgb'][1]}` → `{gw['after_rgb'][1]}`
        - **B:** `{gw['before_rgb'][2]}` → `{gw['after_rgb'][2]}`

        **Why Colour Correction Does Not Always Improve Classification:**
        - `HOG` (our strongest shape descriptor) computes gradients on the max-gradient channel and normalizes each block, making it largely invariant to global illuminant shifts.
        - Naive Gray World assumes the scene average is grey — on a bright red Stop or blue Go-Straight sign, unconstrained gains distort true sign hue. Bounding gains to `[0.75, 1.35]` using only mid-luma near-neutral pixels avoids harming sign colours.
        """
    )
