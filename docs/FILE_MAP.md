# File map by team ownership

## Frontend
- frontend/app.py: complete six-page Streamlit UI.
- frontend/legacy/app_legacy.py: previous smaller UI retained for reference.
- app.py and app5.py: root compatibility launchers.

## Backend/database
- backend/api.py: FastAPI health, registration and login routes.
- backend/database/db.py: SQLite connection and initialization.
- backend/database/schema.sql: users and auth_tokens tables.
- api.py: root ASGI compatibility launcher.

## ML and workflow
- ml/models/final_model.pkl: existing LightGBM recommendation model.
- ml/models/yield_model.pkl: existing Random Forest yield model.
- ml/data/raw/: APY source files, archived dataset and mandi price source.
- ml/data/processed/: cleaned/joined data, district coordinates and weather intermediates.
- ml/data/runtime/: files read by the running application.
- ml/inference.py: shared model-loading and prediction logic used by the frontend.
- ml/workflow/notebooks/: training notebooks.
- ml/workflow/scripts/: coordinate and weather data collection scripts.

backend/database/kisanmitra.db is generated locally from schema.sql and intentionally not committed.
