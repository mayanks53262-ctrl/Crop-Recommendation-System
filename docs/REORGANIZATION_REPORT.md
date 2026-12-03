# Reorganization report

The project has been arranged into frontend, backend/database, and ML/workflow ownership areas. The full six-page Streamlit UI is in frontend/app.py; shared model and data functions are in ml/inference.py. The FastAPI authentication API and SQLite schema are in backend/.

Existing trained model binaries and dataset files were copied into their new folders without retraining or changing their data values. The local runtime database file is not committed; its schema is preserved.

The smaller UI, source API, original notebooks and source README are retained under frontend/legacy or docs/reference for reference. The original repository .git directory was not copied; this migration is committed as a new branch in the destination repository so its existing Git history is preserved.

The full Streamlit browser experience should be tested locally after checkout. The API remains separate from the Streamlit UI and prediction-history storage is not implemented in this snapshot.
