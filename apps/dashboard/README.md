# Classical CV Sign Detection — Interactive Streamlit Dashboard

An interactive 7-page technical dashboard explaining the 8-stage physics-ordered image restoration pipeline, 7-view feature engineering (`8,132-D`), calibrated classical ML ensemble, and engineering ablations across all 7 traffic sign classes.

> Works standalone — requires **no FastAPI backend, no API keys, and no `.env` secrets**.

## Local Execution (with `uv`)

From the repository root:

```bash
uv run streamlit run apps/dashboard/app.py
```

## Deploy to Streamlit Community Cloud

1. Push the repository (including `apps/dashboard/assets/` and `apps/dashboard/requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repository and branch (`main`).
4. Set **Main file path** to:
   ```text
   apps/dashboard/app.py
   ```
5. Click **Deploy**. Streamlit Community Cloud automatically installs `apps/dashboard/requirements.txt` (using `opencv-python-headless` for Linux containers).
