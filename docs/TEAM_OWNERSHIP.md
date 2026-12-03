# Team ownership and Git workflow

## Part 1 — Frontend
Owner: frontend contributor
- Own `frontend/`.
- Main app: `frontend/app.py`.
- The app currently provides Home, Crop Recommendation, Crop Details, Yield Prediction, Weather Explorer, and Project Statistics.
- Use the shared ML entry points in `ml/inference.py`; coordinate changes to that interface with the ML owner.

## Part 2 — Backend and database
Owner: backend/database contributor
- Own `backend/`.
- FastAPI endpoints: `backend/api.py`.
- SQLite schema: `backend/database/schema.sql`.
- Runtime SQLite file: `backend/database/kisanmitra.db` (generated locally and ignored by Git).
- The current Streamlit application is not yet wired to call the authentication API; treat that as a separately coordinated integration task.

## Part 3 — ML and data workflow
Owner: ML lead
- Own `ml/`.
- Models: `ml/models/`.
- Datasets: `ml/data/raw/`, `ml/data/processed/`, and `ml/data/runtime/`.
- Training notebooks: `ml/notebooks/`.
- Data-collection/preparation scripts: `ml/scripts/`.
- Shared prediction boundary: `ml/inference.py`.

## Shared files
Coordinate edits to:
- Root `app.py`, `app5.py`, and `api.py` launchers.
- Root `README.md`, `requirements.txt`, `.gitignore`, and `pyproject.toml`.
- `ml/inference.py` public method names and input/output conventions.

Avoid maintaining duplicate copies of model and runtime data in multiple folders.

## Suggested Git workflow
Each contributor should work on a separate branch:
- `frontend/<short-task-name>`
- `backend/<short-task-name>`
- `ml/<short-task-name>`

Push the branch and open a pull request into `main`. Do not have all contributors push directly to `main`; review integration changes together. Each contributor needs write access to the repository.
