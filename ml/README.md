# Machine learning and data workflow

Owned by the ML/workflow contributor.

- models/: the existing LightGBM and Random Forest model binaries.
- data/raw/: source datasets and archive.
- data/processed/: cleaned, joined, coordinate and weather outputs.
- data/runtime/: files loaded by the live application.
- inference.py: shared recommendation/yield inference interface.
- workflow/notebooks/ and workflow/scripts/: training and data preparation assets.

Do not retrain models just to launch the application. Normal inference uses the existing model files.
