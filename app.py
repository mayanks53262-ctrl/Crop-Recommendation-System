"""Compatibility launcher for the reorganized KisanMitra project."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "frontend/app.py"), run_name="__main__")
