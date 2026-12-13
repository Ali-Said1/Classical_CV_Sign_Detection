"""Pipeline diagrams."""

from __future__ import annotations

from typing import Sequence

import streamlit as st


def _road(steps: Sequence[tuple[str, str]]) -> str:
    cells = "".join(
        f'<div style="flex:1 1 130px;border-top:4px solid {color};padding-top:8px;'
        f'font-size:13px;line-height:1.35;transition:border-color .2s;">{text}</div>'
        for text, color in steps
    )
    return f'<div style="display:flex;flex-wrap:wrap;gap:12px 4px;margin:.5rem 0 1rem;">{cells}</div>'


def render_pipeline_stepper_diagram(stage_titles: Sequence[str], active_idx: int) -> None:
    steps = [
        (f"<b>{t}</b>" if i == active_idx else t,
         "#4A82D4" if i == active_idx else "#A9C4EA" if i < active_idx else "#2A3F60")
        for i, t in enumerate(stage_titles)
    ]
    st.markdown(_road(steps), unsafe_allow_html=True)


def render_end_to_end_architecture() -> None:
    parts = [
        ("Raw crop", "25–216 px"),
        ("Cleaning", "8 gated stages, 64×64"),
        ("Features", "7 views, 8,132-D"),
        ("Stage 1", "0.40·HGB<sup>1/1.5</sup> + 0.60·LR"),
        ("Stage 2", "digit specialist for {0, 1}"),
        ("Fusion", "raw view if glare or rain"),
        ("Class", "0–6"),
    ]
    st.markdown(_road([(f"<b>{a}</b><br>{b}", "#4A82D4") for a, b in parts]), unsafe_allow_html=True)
