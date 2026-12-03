# KisanMitra

KisanMitra is organized into three team-owned areas while preserving the existing Streamlit application, FastAPI authentication API, datasets, and trained models.

## Project areas

- `frontend/`: six-page Streamlit application and its legacy three-screen version.
- `backend/`: FastAPI registration/login endpoints and SQLite schema.
- `ml/`: model artifacts, inference boundary, data, notebooks, and preparation scripts.

The root `app.py`, `app5.py`, and `api.py` are compatibility entry points. The full Streamlit UI is in `frontend/app.py`.

## Run locally

Install the combined dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the full Streamlit application:

```bash
python -m streamlit run app.py
```

Start the separate FastAPI authentication service in another terminal:

```bash
python -m uvicorn api:app --reload
```

The Streamlit interface is available at http://localhost:8501 and the API at http://127.0.0.1:8000.

## Important integration note

The FastAPI authentication service and SQLite database are a separate backend component. The existing Streamlit application does not currently call the authentication API. The database is created at `backend/database/kisanmitra.db` when the API starts; that runtime database file is intentionally ignored by Git.

## Machine-learning assets

- `ml/models/final_model.pkl`: LightGBM crop-recommendation model.
- `ml/models/yield_model.pkl`: Random Forest yield-prediction model.
- `ml/data/runtime/`: files read by the existing application.
- `ml/data/raw/` and `ml/data/processed/`: source and prepared data.
- `ml/notebooks/`: existing model/data notebooks.
- `ml/scripts/`: coordinate and weather preparation scripts.
- `ml/inference.py`: shared model-loading and prediction boundary used by the frontend.

No model is retrained at application startup.

## Team ownership

See [docs/TEAM_OWNERSHIP.md](docs/TEAM_OWNERSHIP.md) and [docs/FILE_MAP.md](docs/FILE_MAP.md). Work in separate branches and open pull requests into `main`; coordinate changes to root launchers, requirements, and the inference interface.

## Preserved behavior

This organization does not intentionally alter datasets, season mapping, model features, or training outputs. The smaller Streamlit version is preserved under `frontend/legacy/app.py`.
