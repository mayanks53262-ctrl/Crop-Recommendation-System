# Backend and database

Owned by the backend/database contributor.

- api.py: FastAPI health, registration and login routes.
- database/db.py: SQLite connection and schema initialization.
- database/schema.sql: canonical users and auth_tokens tables.
- database/kisanmitra.db: generated locally at runtime and not committed.

Run from the repository root: uvicorn api:app --reload --port 8000.

The current API provides registration, login, token creation and health check. It is not yet integrated with the Streamlit frontend and does not implement prediction history.
