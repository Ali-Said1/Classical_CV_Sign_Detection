"""Plotly charts for EDA, feature inspection, evaluation, and engineering ablations."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

px.defaults.color_discrete_sequence = ["#4A82D4", "#E0685F", "#B7791F", "#2F7D62", "#6B5B95", "#E8EEF7", "#A9C4EA"]


def _apply_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=20, r=20, t=80, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12, family="Overpass, sans-serif"),
        transition=dict(duration=300),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#2A3F60")
    fig.update_yaxes(showgrid=True, gridcolor="#2A3F60")
    return fig


def class_distribution_chart(class_info: Dict[int, Dict[str, Any]]) -> go.Figure:
    ids = sorted(class_info.keys())
    names = [f"{i}: {class_info[i]['name']}" for i in ids]
    raw_counts = [class_info[i]["source_imgs"] for i in ids]
    aug_counts = [class_info[i]["source_imgs"] * class_info[i]["aug_copies"] for i in ids]

    fig = go.Figure(
        data=[
            go.Bar(name="Source Frames (Training Set)", x=names, y=raw_counts, marker_color="#4A82D4"),
            go.Bar(name="Balanced Augmented Target", x=names, y=aug_counts, marker_color="#A9C4EA"),
        ]
    )
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    return _apply_layout(fig, "Class Imbalance: Source Frames vs. Oversampled Training Targets", height=400)


def eda_histogram(points: List[Dict[str, Any]], field: str, label: str, nbins: int = 30) -> go.Figure:
    vals = [p[field] for p in points]
    classes = [f"Class {p['cls']}" for p in points]
    fig = px.histogram(
        x=vals,
        color=classes,
        nbins=nbins,
        barmode="overlay",
        opacity=0.68,
        labels={"x": label, "color": "Class"},
    )
    return _apply_layout(fig, f"Distribution of {label}", height=360)


def eda_scatter(points: List[Dict[str, Any]], x_field: str, y_field: str, x_label: str, y_label: str) -> go.Figure:
    fig = px.scatter(
        x=[p[x_field] for p in points],
        y=[p[y_field] for p in points],
        color=[f"Class {p['cls']}" for p in points],
        opacity=0.65,
        labels={"x": x_label, "y": y_label, "color": "Class"},
    )
    return _apply_layout(fig, f"{y_label} vs. {x_label}", height=380)


def trigger_rates_chart(overall_rates: Dict[str, float]) -> go.Figure:
    stages = [k for k in overall_rates.keys() if k != "resize"]
    pcts = [round(overall_rates[k] * 100.0, 1) for k in stages]
    fig = go.Figure(
        go.Bar(
            x=stages,
            y=pcts,
            text=[f"{v:.1f}%" for v in pcts],
            textposition="outside",
            marker_color="#4A82D4",
        )
    )
    fig.update_yaxes(range=[0, max(pcts + [35]) * 1.18], title="Trigger Rate (%)")
    return _apply_layout(fig, "Measured Pipeline Stage Trigger Rates Across Training Set (n=8,130)", height=360)


def confusion_matrix_heatmap(cm: Sequence[Sequence[int]], labels: Sequence[str], title: str) -> go.Figure:
    cm_arr = np.asarray(cm, dtype=np.int32)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    pct = (cm_arr / row_sums) * 100.0
    text = [[f"{cm_arr[i, j]}<br>({pct[i, j]:.1f}%)" for j in range(cm_arr.shape[1])] for i in range(cm_arr.shape[0])]

    fig = go.Figure(
        data=go.Heatmap(
            z=pct,
            x=list(labels),
            y=list(labels),
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#16263D"], [1, "#4A82D4"]],
            zmin=0,
            zmax=100,
            colorbar=dict(title="Row %"),
        )
    )
    fig.update_xaxes(title="Predicted Class")
    fig.update_yaxes(title="True Class", autorange="reversed")
    return _apply_layout(fig, title, height=440)


def ablation_bar_chart(rows: List[Dict[str, Any]]) -> go.Figure:
    subsets = [r["subset"] for r in rows]
    fig = go.Figure(
        data=[
            go.Bar(name="v1 (4 views)", x=subsets, y=[r["v1_4views"] * 100 for r in rows], marker_color="#6B7F9E"),
            go.Bar(name="v2 (7 views + dual-view)", x=subsets, y=[r["v2_7views"] * 100 for r in rows], marker_color="#4A82D4"),
        ]
    )
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_yaxes(range=[94, 100.2], title="Accuracy (%)")
    return _apply_layout(fig, "Robustness by Degradation (11,820 Unseen-Track Augmented Frames)", height=380)


def progression_chart(rows: List[Dict[str, Any]]) -> go.Figure:
    systems = [r["system"] for r in rows]
    fig = go.Figure(
        data=[
            go.Bar(name="Accuracy", x=systems, y=[r["accuracy"] * 100 for r in rows], marker_color="#4A82D4"),
            go.Bar(name="Macro F1", x=systems, y=[r["macro_f1"] * 100 for r in rows], marker_color="#A9C4EA"),
            go.Bar(name="Class 0 F1", x=systems, y=[r["class0_f1"] * 100 for r in rows], marker_color="#E0685F"),
        ]
    )
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_yaxes(range=[45, 102], title="Score (%)")
    return _apply_layout(fig, "Benchmark Progression on Unseen Tracks (n=1,680)", height=420)


def feature_vector_chart(vec: np.ndarray, title: str) -> go.Figure:
    v = np.asarray(vec, dtype=np.float32)
    step = max(1, len(v) // 300)
    idx = np.arange(0, len(v), step)
    fig = go.Figure(
        go.Scatter(x=idx, y=v[idx], mode="lines", line=dict(color="#A9C4EA", width=1.4), fill="tozeroy")
    )
    fig.update_xaxes(title="Feature Dimension Index")
    fig.update_yaxes(title="Normalized Value")
    return _apply_layout(fig, title, height=280)
