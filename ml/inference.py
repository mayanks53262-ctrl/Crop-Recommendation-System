"""Small, shared inference boundary for the existing KisanMitra models.

Training and data preparation remain in ml/notebooks and ml/scripts.
The Streamlit frontend prepares feature rows; this module owns model loading
and prediction calls so UI code does not load pickle files directly.
"""
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd

PathLike = Union[str, Path]


class ModelInference:
    def __init__(self, recommendation_model_path: PathLike, yield_model_path: PathLike):
        self.yield_model = joblib.load(Path(yield_model_path))
        self.recommendation_model = None
        self.recommendation_error = None
        try:
            self.recommendation_model = joblib.load(Path(recommendation_model_path))
        except Exception as exc:
            # Keep the existing behavior: the yield tool can still load when
            # LightGBM is unavailable, while recommendations show the error.
            self.recommendation_error = str(exc)

    def predict_recommendation(self, features: pd.DataFrame):
        if self.recommendation_model is None:
            raise RuntimeError(self.recommendation_error or "Recommendation model is unavailable")
        return self.recommendation_model.predict(features)

    def predict_yield(self, features: pd.DataFrame):
        """Return yield in q/ha (the saved model was trained on log1p yield)."""
        return np.expm1(self.yield_model.predict(features))
