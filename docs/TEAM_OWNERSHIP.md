# Team ownership and Git workflow

The project remains one Git repository with three ownership areas.

## Frontend contributor
Owns frontend/: Streamlit pages, layout, styling and UI interactions. Do not edit ML model/data or backend files without coordination.

## Backend/database contributor
Owns backend/: FastAPI routes, authentication, SQLite schema and database code. The current API supports registration, login and health checks; it is not yet connected to the Streamlit UI.

## ML/workflow contributor (you)
Owns ml/: model binaries, all raw/processed/runtime datasets, training notebooks, data collection scripts and ml/inference.py. Keep the existing model feature schema and behavior stable unless a change is agreed by the team.

## Shared files
README.md, requirements.txt, .gitignore, pyproject.toml and root launchers are shared integration files. Coordinate edits to these files.

Each member should create a feature branch, work primarily inside their assigned folder, push that branch and open a pull request into main. Avoid three people pushing directly to main concurrently.
