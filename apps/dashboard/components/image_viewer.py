"""Image comparison and stage-progression display helpers."""

from __future__ import annotations

from typing import List, Sequence

import cv2
import numpy as np
import streamlit as st


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_side_by_side(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    left_caption: str = "Original",
    right_caption: str = "Processed",
) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.image(left_rgb, caption=left_caption, width="stretch")
    with c2:
        st.image(right_rgb, caption=right_caption, width="stretch")


def render_stage_strip(
    stages_rgb: Sequence[np.ndarray],
    titles: Sequence[str],
    active_idx: int,
) -> None:
    cols = st.columns(len(stages_rgb))
    for i, (col, img, title) in enumerate(zip(cols, stages_rgb, titles)):
        with col:
            prefix = "Current: " if i == active_idx else ""
            st.image(img, caption=f"{prefix}{title}", width="stretch")
