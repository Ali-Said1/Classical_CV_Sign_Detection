"""Theme styling and KPI metric card components (original clean style + smooth transitions)."""

from __future__ import annotations

from typing import Sequence, Tuple

import streamlit as st


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;700&display=swap');
        html, body, .stApp, .stApp :is(p, li, h1, h2, h3, label, button, input, a) {
            font-family: 'Overpass', system-ui, sans-serif;
        }
        .block-container { max-width: 1120px; padding-top: 3.5rem; animation: cv-in .25s ease-out; }
        @keyframes cv-in { from { opacity: 0 } to { opacity: 1 } }
        h1 { font-size: 2rem !important; letter-spacing: -.01em; }
        h2, h3 { font-size: 1.2rem !important; margin-top: 1.25rem; }
        [data-testid="stSidebar"] { background: #16263D; border-right: 1px solid #2A3F60; }
        [data-testid="stSidebarNav"] a { border-radius: 6px; transition: background-color .15s; }
        [data-testid="stSidebarNav"] li:first-child a span { visibility: hidden; position: relative; min-width: 6rem; }
        [data-testid="stSidebarNav"] li:first-child a span::after { content: "Overview"; visibility: visible; position: absolute; left: 0; top: 0; }
        [data-testid="stButton"] button { border-radius: 6px; transition: background-color .15s, border-color .15s, color .15s; }
        .kpis { display: flex; flex-wrap: wrap; gap: 1px;
                background: #2A3F60; border: 1px solid #2A3F60; border-radius: 8px; overflow: hidden; margin: .75rem 0 1rem; }
        .kpi { flex: 1 1 200px; background: #16263D; padding: 1rem 1.1rem; }
        .kpi span, .kpi small { display: block; color: #9FB0C8; font-size: .85rem; }
        .kpi b { display: block; font-size: 1.6rem; font-variant-numeric: tabular-nums; margin: .15rem 0; }
        .badge-on, .badge-off { display: inline-block; padding: 0 .5rem; border-radius: 4px; font-size: .8rem; font-weight: 600; }
        .badge-on { background: #4A82D4; color: white; }
        .badge-off { background: #1D3050; color: #9FB0C8; }
        @media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: Sequence[Tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="kpi"><span>{label}</span><b>{value}</b><small>{sub}</small></div>'
        for label, value, sub in items
    )
    st.markdown(f'<div class="kpis">{cards}</div>', unsafe_allow_html=True)


def render_stage_badge(triggered: bool, enabled: bool = True) -> str:
    if not enabled:
        return '<span class="badge-off">Disabled</span>'
    if triggered:
        return '<span class="badge-on">Fired</span>'
    return '<span class="badge-off">Bypassed</span>'
