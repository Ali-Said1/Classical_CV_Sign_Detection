"""Page 7 — Engineering Decisions and Experiments."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.charts import progression_chart
from components.metrics import inject_theme
from utils.data_loader import BENCHMARK_5CLS

st.set_page_config(page_title="7. Engineering Decisions", layout="wide")
inject_theme()

st.title("7. Engineering Decisions & Ablation Log")
st.caption("Every design choice was judged by unseen-track downstream F1 — never by pixel MAE or visual appearance alone.")

st.plotly_chart(progression_chart(BENCHMARK_5CLS["progression"]), width="stretch")

EXPERIMENTS = [
    {
        "topic": "Validation Split Strategy (Track vs. Frame)",
        "decision": "Adopted (track_id % 4 == 3)",
        "problem": "Consecutive frames in a 30-frame approach track are near-duplicates.",
        "hypothesis": "Random frame splitting leaks background/lighting cues across train and test.",
        "experiment": "Compared random 75/25 frame split against physical-sign track split.",
        "observation": "Random frame splits inflated accuracy to >99.8% while hiding Class 0 failure.",
        "impact": "Honest baseline established on unseen physical signs (1,680 frames).",
    },
    {
        "topic": "Rain 1/0.85 Gain Compensation",
        "decision": "Rejected",
        "problem": "Rain streaks darken the ambient image by ~0.85×.",
        "hypothesis": "Dividing by 0.85 restores pixel brightness and should help classification.",
        "experiment": "Evaluated pixel MAE and downstream F1 with vs. without 1/0.85 gain scaling.",
        "observation": "Pixel MAE improved by -54%, yet Macro F1 dropped -2.4% and Class 0 F1 fell -11.1% (HOG is already block-normalized and scale-invariant).",
        "impact": "Removed gain boost — proving pixel-level improvement != downstream ML improvement.",
    },
    {
        "topic": "Hough Circle Localization Crop Before Classification",
        "decision": "Rejected",
        "problem": "Need centred sign ROIs to separate '20' vs '30'.",
        "hypothesis": "Cropping detected Hough circles focuses features on the inner sign.",
        "experiment": "Classified Hough-cropped ROIs in Stage 1 (`HGB with Hough crop`).",
        "observation": "Hough missed ~2% of circles, jittered frame-to-frame, and mixed cropped/uncropped domains — collapsing accuracy to 90.95% (125 Class 1 signs sent to Class 2).",
        "impact": "Replaced with fixed deterministic ROIs (`hog_center`, `digit01`, `center_robust`) -> zero dropouts.",
    },
    {
        "topic": "Glare Gamma (2.2 -> 1.6) & Despiking",
        "decision": "Adopted (gamma 1.6, despike off)",
        "problem": "Strong glare veil inversion clipped dark digits and despiking blurred small strokes.",
        "hypothesis": "C1 smooth-toe unblending + gentler LAB L* gamma 1.6 preserves digit edges.",
        "experiment": "Ablated gamma 2.2 vs. 1.6 and despiking on crops <= 40 px.",
        "observation": "Despiking smeared thin '2' vs '3' strokes; gamma 1.6 + C1 toe preserved gradients.",
        "impact": "Glare subset accuracy rose +1.92% (0.9647 -> 0.9839) in v2.",
    },
    {
        "topic": "Tiled CLAHE vs. Global Capped CLHE",
        "decision": "Adopted Global CLHE",
        "problem": "Flat contrast on small 32–48 px traffic sign crops.",
        "hypothesis": "Global 1×1 CLHE (clipLimit=2.0, |dL|<=20) avoids tile boundary artefacts.",
        "experiment": "Compared 8×8 tiled CLAHE against global capped CLHE.",
        "observation": "Tiled CLAHE created blotchy halos around sign borders on low-res crops.",
        "impact": "Cleaner edge contrast without spurious HOG gradients.",
    },
    {
        "topic": "Nystroem RBF Third Learner & Alternative Descriptors",
        "decision": "Rejected / Omitted",
        "problem": "Testing whether a kernel RBF approximation or SURF/RIFT adds diversity.",
        "hypothesis": "Adding a 3rd learner or rotation-invariant descriptors might boost accuracy.",
        "experiment": "Added Nystroem RBF to ensemble; tested SURF, RIFT, and VLAD.",
        "observation": "Nystroem RBF gave no accuracy gain while doubling bundle size (5.24 -> 11.97 MiB); signs are upright so RIFT/SURF were slower/redundant.",
        "impact": "Kept compact 5.80 MiB 2-learner calibrated ensemble.",
    },
]

st.subheader("Experiment Explorer")
status_filter = st.multiselect(
    "Filter by Outcome",
    options=sorted({e["decision"] for e in EXPERIMENTS}),
    default=sorted({e["decision"] for e in EXPERIMENTS}),
)

for exp in EXPERIMENTS:
    if exp["decision"] not in status_filter:
        continue
    with st.expander(f"{exp['topic']} — [{exp['decision']}]", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Problem:** {exp['problem']}")
            st.markdown(f"**Hypothesis:** {exp['hypothesis']}")
            st.markdown(f"**Experiment:** {exp['experiment']}")
        with c2:
            st.markdown(f"**Observation:** {exp['observation']}")
            st.markdown(f"**Quantitative Impact:** {exp['impact']}")
            st.markdown(f"**Final Decision:** `{exp['decision']}`")
