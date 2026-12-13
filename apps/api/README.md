# Classical CV Traffic Sign Recognition — FastAPI Service

REST inference API wrapping the 7-class `model/model_bundle.joblib` pipeline (`SignCleaningPipeline` → 7-view 8,132-D features → calibrated `EnsembleHelperClassifier` + dual-view fusion), protected by a 256-bit `API_KEY`.

## Local Setup (with `uv`)

1. Ensure `.env` exists at the repository root with your generated key:
   ```bash
   echo "API_KEY=$(openssl rand -hex 32)" > .env
   ```
2. Run the API from the repository root:
   ```bash
   uv run uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --reload
   ```
3. Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

## Endpoints

- `GET /health` — Public health check (for Render).
- `GET /model/info` — Protected model metadata (`X-API-Key` required).
- `POST /predict` — Protected single-image classification (`file`, optional `?include_trace=true&include_probabilities=true`).
- `POST /predict/batch` — Protected multi-image batch classification (`files`, max 64 images).

### Example `curl`

```bash
curl -X POST "http://127.0.0.1:8000/predict?include_trace=true&include_probabilities=true" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@apps/dashboard/assets/samples/5/00014_00000_00000.png"
```

## Render Deployment

- **Build Command:** `pip install -r apps/api/requirements.txt`
- **Start Command:** `uvicorn apps.api.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/health`
- **Environment Variables:** Set `API_KEY` in the Render dashboard (use `openssl rand -hex 32`).
