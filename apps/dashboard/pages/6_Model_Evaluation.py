"""Page 6 — Model Evaluation (5-Class Benchmark & 7-Class Evaluation)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.charts import ablation_bar_chart, confusion_matrix_heatmap
from components.metrics import inject_theme, render_kpi_row
from utils.data_loader import BENCHMARK_5CLS, BENCHMARK_7CLS, CLASS_NAMES

st.set_page_config(page_title="6. Model Evaluation", layout="wide")
inject_theme()

st.title("6. Model Evaluation & Safety Analysis")
st.caption("Measured unseen-track performance on both the documented 5-class benchmark and the extended 7-class evaluation.")

tab7, tab5 = st.tabs(["7-Class Evaluation (0..6)", "5-Class Documented Benchmark (0..4)"])

with tab7:
    ext = BENCHMARK_7CLS["extracted_classes"]
    ts_un = BENCHMARK_7CLS["training_set_unseen"]
    aug_un = BENCHMARK_7CLS["augmented_unseen"]

    render_kpi_row([
        ("Training Set [UNSEEN]", f"{ts_un['accuracy']*100:.2f}%", f"n={ts_un['n']:,} · Macro F1 {ts_un['macro_f1']*100:.2f}%"),
        ("Extracted Classes (0..6)", f"{ext['accuracy']*100:.2f}%", f"n={ext['n']:,} · {ext['errors']} errors · Macro F1 {ext['macro_f1']*100:.2f}%"),
        ("Augmented Unseen Tracks", f"{aug_un['accuracy']*100:.2f}%", f"n={aug_un['n']:,} · Macro F1 {aug_un['macro_f1']*100:.2f}%"),
        ("New Classes (5 & 6) F1", "0.997 / 0.995", "On Training Set [UNSEEN] (0.985 / 0.966 Extracted)"),
    ])

    dataset_choice = st.radio(
        "Select 7-Class Confusion Matrix",
        ["Extracted Classes (n=2,640)", "Augmented Unseen Tracks (n=14,460)"],
        horizontal=True,
    )
    labels_7 = [f"{i}: {CLASS_NAMES[i]}" for i in range(7)]
    cm = np.array(ext["cm"] if "Extracted" in dataset_choice else aug_un["cm"], dtype=np.int32)

    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
        st.plotly_chart(confusion_matrix_heatmap(cm, labels_7, f"7-Class Confusion Matrix — {dataset_choice}"), width="stretch")
    with c_right:
        st.subheader("Per-Class Precision / Recall / F1")
        rows = []
        for i in range(7):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum() - tp)
            fn = int(cm[i, :].sum() - tp)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2 * prec * rec) / max(prec + rec, 1e-12)
            rows.append({
                "Class": f"{i}: {CLASS_NAMES[i]}",
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1": round(f1, 4),
                "FP": fp,
                "FN": fn,
            })
        st.dataframe(rows, width="stretch", hide_index=True)

        st.subheader("Inspect Specific Confusion Cell")
        t_cls = st.selectbox("True Class", options=list(range(7)), format_func=lambda i: f"{i}: {CLASS_NAMES[i]}")
        p_cls = st.selectbox("Predicted Class", options=list(range(7)), index=3, format_func=lambda i: f"{i}: {CLASS_NAMES[i]}")
        st.metric(f"Count: True {t_cls} → Pred {p_cls}", int(cm[t_cls, p_cls]))

    st.subheader("Augmented Unseen Tracks by Degradation (n=14,460)")
    st.dataframe(aug_un["by_defect"], width="stretch", hide_index=True)

with tab5:
    render_kpi_row([
        ("Unseen-Track Accuracy", f"{BENCHMARK_5CLS['accuracy']*100:.2f}%", f"{BENCHMARK_5CLS['errors']} / {BENCHMARK_5CLS['unseen_frames']:,} errors"),
        ("Macro F1", f"{BENCHMARK_5CLS['macro_f1']*100:.2f}%", "Weighted across 5 equal classes"),
        ("Class 0 (20 km/h) F1", f"{BENCHMARK_5CLS['class0_f1']*100:.2f}%", "27 / 30 recalled on single held-out track"),
        ("Latency Budget", f"{BENCHMARK_5CLS['latency_ms']:.2f} ms", "20.76 ms clean + 3.00 ms feat + 1.81 ms clf"),
    ])
    st.plotly_chart(ablation_bar_chart(BENCHMARK_5CLS["degradation_ablation"]), width="stretch")
    st.dataframe(BENCHMARK_5CLS["per_class"], width="stretch", hide_index=True)

st.divider()
st.subheader("Road-Safety Perspective: False Positives vs. False Negatives")
st.markdown(
    """
    - **Speed Limit 20 → 30 Confusion (`FN` on Class 0):** Missing a `20 km/h` school-zone sign and predicting `30 km/h` is safety-critical because the vehicle overestimates the legal speed limit by 50%.
    - **Stop (`5`) → Priority (`3`) Confusion:** On `Extracted Classes` (`6 / 270` errors), red-bordered octagonal `Stop` signs under blur/low contrast were confused with red-bordered triangular `Priority` signs — an asymmetric safety risk where yielding/stopping is required.
    - **Validation vs. Test Honesty:** As documented in `README.md`, repeated tuning on `track_id % 4 == 3` makes it a **held-out validation split** rather than a single-use test set; `Extracted Classes` (`2,640`) provides an independent check.
    """
)
