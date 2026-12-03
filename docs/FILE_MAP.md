# KisanMitra file map

This is the organized layout committed from the existing KisanMitra source snapshot.

## Frontend
- `frontend/app.py` — complete six-page Streamlit UI (based on the previous `app5.py`).
- `frontend/legacy/app.py` — preserved three-screen Streamlit version.
- Root `app.py` and `app5.py` — compatibility launchers to the full UI.

## Backend and database
- `backend/api.py` — FastAPI registration, login, password hashing, and token endpoints.
- `backend/database/schema.sql` — SQLite schema.
- Root `api.py` — compatibility import for `uvicorn api:app`.
- The SQLite database file is generated at runtime in `backend/database/kisanmitra.db` and is not committed.

## ML and workflow
- `ml/models/final_model.pkl` — LightGBM crop-recommendation model.
- `ml/models/yield_model.pkl` — Random Forest yield-prediction model.
- `ml/inference.py` — model-loading and prediction boundary imported by the frontend.
- `ml/data/raw/` — APY input files, archived source data, and mandi-price input.
- `ml/data/processed/` — cleaned crop data, district coordinates, and intermediate weather files.
- `ml/data/runtime/` — CSV files read by the application.
- `ml/notebooks/` — existing recommendation and yield notebooks.
- `ml/scripts/` — coordinate and weather collection scripts.

## Source-to-destination mapping

| Original file | New location |
|---|---|
| `APY.csv` | `ml/data/raw/APY.csv` |
| `APY_original.csv` | `ml/data/raw/APY_original.csv` |
| `APY_recovered.csv` | `ml/data/raw/APY_recovered.csv` |
| `archive (17).zip` | `ml/data/raw/archive (17).zip` |
| Mandi price CSV | `ml/data/raw/Market_Wise_Price_Arrival_...` |
| `crop_clean.csv` | `ml/data/processed/crop_clean.csv` |
| `crop_weather.csv` | `ml/data/processed/crop_weather.csv` |
| District/coordinate/weather intermediate CSVs | `ml/data/processed/` |
| `final_data.csv` | `ml/data/runtime/final_data.csv` |
| `crop_reference.csv` | `ml/data/runtime/crop_reference.csv` |
| `state_weather.csv` | `ml/data/runtime/state_weather.csv` |
| `data/clean_yield_data.csv` | `ml/data/runtime/clean_yield_data.csv` |
| `data/hist_avg_yield.csv` | `ml/data/runtime/hist_avg_yield.csv` |
| `data/rain_normal.csv` | `ml/data/runtime/rain_normal.csv` |
| `final_model.pkl` | `ml/models/final_model.pkl` |
| `models/yield_model.pkl` | `ml/models/yield_model.pkl` |
| Both notebooks | `ml/notebooks/` |
| Coordinate/weather scripts | `ml/scripts/` |
| `app5.py` | `frontend/app.py` (paths updated to use `ml/`) |
| `app.py` | `frontend/legacy/app.py` |
| `api.py` | `backend/api.py` (database path updated) |

## Notes
- Datasets and model binaries are carried over unchanged; the two APY source files remain separate as they were in the source.
- No records are deduplicated, aggregated, or relabeled as part of this file organization.
- Existing crop/season mapping and feature logic are retained.
- The previous SQLite file is treated as runtime state; the API recreates its tables from the schema. The uploaded database snapshot was reported as having no user or token rows.
