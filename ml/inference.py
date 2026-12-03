"""KisanMitra inference and data-access layer.

This module contains model loading and prediction logic only. It does not import
Streamlit, so the frontend and future API clients can reuse the same functions.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "ml" / "data"
RUNTIME_DIR = DATA_DIR / "runtime"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"

ALIAS = {
    "andaman and nicobar island": "andaman and nicobar islands",
    "laddak": "ladakh",
    "laddakh": "ladakh",
    "the dadra and nagar haveli": "dadra and nagar haveli",
}

EXTRA_REF = {
    "Arecanut": (45000, 150000, "High"),
    "Cashewnut": (12000, 60000, "Medium"),
    "Black Pepper": (50000, 150000, "High"),
    "Cardamom": (120000, 250000, "High"),
    "Cowpea(Lobia)": (5500, 22000, "Low"),
    "Guar Seed": (5500, 20000, "Low"),
    "Horse-Gram": (5000, 18000, "Low"),
    "Khesari": (4000, 18000, "Low"),
    "Moth": (6000, 18000, "Low"),
    "Tobacco": (15000, 80000, "High"),
}

LOW_CONFIDENCE_CROPS = {
    "Cardamom", "Black Pepper", "Cashewnut", "Niger Seed", "Castor Seed",
    "Sesamum", "Tobacco", "Safflower", "Dry Chillies",
}

# Crop: (minimum temperature °C, maximum temperature °C, minimum seasonal rain mm).
# These are the same approximate values used by the original application.
IDEAL_WEATHER = {
    "Rice": (20, 35, 600), "Wheat": (10, 25, 100), "Maize": (18, 32, 300),
    "Gram": (15, 30, 60), "Rapeseed &Mustard": (10, 25, 60),
    "Groundnut": (22, 32, 300), "Soyabean": (20, 32, 400),
    "Sugarcane": (20, 35, 800), "Potato": (10, 25, 100), "Onion": (13, 30, 100),
    "Bajra": (25, 35, 250), "Jowar": (25, 35, 300), "Ragi": (20, 32, 300),
    "Barley": (10, 25, 80), "Urad": (22, 35, 300),
    "Moong(Green Gram)": (22, 35, 300), "Masoor": (10, 25, 60),
    "Arhar/Tur": (20, 35, 400), "Sunflower": (20, 32, 250),
    "Sesamum": (22, 35, 250), "Safflower": (15, 30, 100),
    "Niger Seed": (18, 30, 300), "Castor Seed": (20, 35, 300),
    "Linseed": (10, 25, 80), "Garlic": (10, 25, 100),
    "Ginger": (20, 32, 600), "Turmeric": (20, 32, 600),
    "Dry Chillies": (20, 32, 400), "Coriander": (15, 28, 100),
    "Sweet Potato": (20, 32, 400), "Tapioca": (22, 35, 600),
    "Banana": (20, 35, 800), "Arecanut": (20, 32, 1000),
    "Cashewnut": (22, 35, 600), "Black Pepper": (20, 32, 1000),
    "Cardamom": (15, 28, 1000), "Cowpea(Lobia)": (22, 35, 300),
    "Guar Seed": (25, 35, 250), "Horse-Gram": (22, 35, 250),
    "Khesari": (12, 28, 100), "Moth": (25, 38, 150), "Tobacco": (18, 32, 300),
}
IDEAL_WEATHER_LOWER = {k.lower(): (k, v) for k, v in IDEAL_WEATHER.items()}

RAIN_FACTOR = {
    "Kam (below normal)": 0.85,
    "Theek (normal)": 1.0,
    "Zyada (above normal)": 1.0,
}
FERTILIZER_FACTOR = {
    "Kam (less than recommended)": 0.85,
    "Recommended jitna": 1.0,
    "Zyada (more than recommended)": 1.0,
}


@dataclass
class Assets:
    recommendation_data: pd.DataFrame
    crop_reference: pd.DataFrame
    state_weather: pd.DataFrame
    yield_data: pd.DataFrame
    rain_normal: dict[str, float]
    yield_model: Any
    recommendation_model: Any
    recommendation_model_error: str | None
    categories: dict[str, list]
    performance_thresholds: pd.DataFrame
    next_year: int


@lru_cache(maxsize=1)
def load_assets() -> Assets:
    """Load the existing runtime datasets and trained models once per process."""
    required = [
        RUNTIME_DIR / "final_data.csv",
        RUNTIME_DIR / "crop_reference.csv",
        RUNTIME_DIR / "state_weather.csv",
        RUNTIME_DIR / "clean_yield_data.csv",
        RUNTIME_DIR / "rain_normal.csv",
        MODEL_DIR / "yield_model.pkl",
        MODEL_DIR / "final_model.pkl",
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required KisanMitra runtime files are missing: " + ", ".join(missing)
        )

    d = pd.read_csv(RUNTIME_DIR / "final_data.csv")
    ref = pd.read_csv(RUNTIME_DIR / "crop_reference.csv").set_index("Crop")
    sw = pd.read_csv(RUNTIME_DIR / "state_weather.csv")
    yd = pd.read_csv(RUNTIME_DIR / "clean_yield_data.csv")
    rain_normal = (
        pd.read_csv(RUNTIME_DIR / "rain_normal.csv")
        .set_index("State")["Rain_normal"]
        .to_dict()
    )
    yield_model = joblib.load(MODEL_DIR / "yield_model.pkl")

    try:
        recommendation_model = joblib.load(MODEL_DIR / "final_model.pkl")
        recommendation_model_error = None
    except Exception as exc:
        # Preserve the original app's graceful fallback when LightGBM is missing
        # or the recommendation pickle cannot be loaded.
        recommendation_model = None
        recommendation_model_error = str(exc)

    sw["_s"] = sw["State"].map(norm)
    categories = {c: sorted(d[c].unique()) for c in ["State", "District", "Crop", "Season"]}
    thresholds = d.groupby("Crop")["Yield"].quantile([0.30, 0.60]).unstack()
    thresholds.columns = ["lo", "hi"]
    next_year = int(d["Crop_Year"].max()) + 1

    return Assets(
        recommendation_data=d,
        crop_reference=ref,
        state_weather=sw,
        yield_data=yd,
        rain_normal=rain_normal,
        yield_model=yield_model,
        recommendation_model=recommendation_model,
        recommendation_model_error=recommendation_model_error,
        categories=categories,
        performance_thresholds=thresholds,
        next_year=next_year,
    )


def norm(value: Any) -> str:
    value = str(value).strip().lower()
    return ALIAS.get(value, value)


# Keep the same globals consumed by the existing UI while keeping ownership here.
ASSETS = load_assets()
d = ASSETS.recommendation_data
ref = ASSETS.crop_reference
sw = ASSETS.state_weather
yd = ASSETS.yield_data
rain_normal = ASSETS.rain_normal
yield_model = ASSETS.yield_model
rec_model = ASSETS.recommendation_model
rec_err = ASSETS.recommendation_model_error
cats = ASSETS.categories
q = ASSETS.performance_thresholds
next_year = ASSETS.next_year
ideal = IDEAL_WEATHER
low_conf = LOW_CONFIDENCE_CROPS


def get_weather(state: str, season: str) -> dict[str, float] | None:
    w = sw[(sw["_s"] == norm(state)) & (sw["Season"].str.lower() == str(season).lower())]
    if w.empty:
        return None
    return {
        "temp": float(w["Temp"].iloc[0]),
        "rain": float(w["Rain"].iloc[0]),
        "hum": float(w["Humidity"].iloc[0]),
    }


def weather_fit(crop: str, weather: dict[str, float] | None):
    """Return (fit label, (tmin,tmax,rmin), temp_ok, rain_ok), or None."""
    if weather is None or crop.lower() not in IDEAL_WEATHER_LOWER:
        return None
    tmin, tmax, rmin = IDEAL_WEATHER_LOWER[crop.lower()][1]
    temp_ok = tmin <= weather["temp"] <= tmax
    rain_ok = weather["rain"] >= rmin
    return ["Poor", "Moderate", "Good"][int(temp_ok) + int(rain_ok)], (tmin, tmax, rmin), temp_ok, rain_ok


def price_info(crop: str):
    for key in ref.index:
        if key.lower() == crop.lower() and pd.notna(ref.loc[key, "Price"]):
            return float(ref.loc[key, "Price"]), float(ref.loc[key, "Cost"]), ref.loc[key, "Effort"]
    for key, value in EXTRA_REF.items():
        if key.lower() == crop.lower():
            return value
    return None, None, "N/A"


def recommend(state: str, district: str, season: str):
    """Run the existing LightGBM district-season crop-ranking logic."""
    if rec_model is None:
        return None
    subset = d[
        (d["State"] == state)
        & (d["District"] == district)
        & (d["Season"] == season)
    ]
    weather = get_weather(state, season)
    output = []
    for crop, group in subset.groupby("Crop"):
        group = group.sort_values("Crop_Year")
        x = pd.DataFrame([{
            "State": state,
            "District": district,
            "Crop": crop,
            "Season": season,
            "Crop_Year": next_year,
            "Prev_Yield": group["Yield"].iloc[-1],
            "Prev3_Avg": group["Yield"].tail(3).mean(),
        }])
        for column in ["State", "District", "Crop", "Season"]:
            x[column] = pd.Categorical(x[column], categories=cats[column])
        predicted_yield = float(rec_model.predict(x)[0])
        performance = (
            "Low" if predicted_yield <= q.loc[crop, "lo"]
            else ("Medium" if predicted_yield <= q.loc[crop, "hi"] else "High")
        )
        price, cost, effort = price_info(crop)
        profit = None if price is None else round(predicted_yield * 10 * price - cost)
        wf = weather_fit(crop, weather)
        output.append({
            "Crop": crop,
            "Performance": performance,
            "Yield (t/ha)": round(predicted_yield, 2),
            "Effort": effort,
            "Weather fit": wf[0] if wf else "N/A",
            "Profit / Loss": "N/A" if profit is None else ("Profit" if profit > 0 else "Loss"),
            "Estimated (Rs/ha)": profit,
            "Confidence": "Low" if crop in low_conf else "OK",
            "_price": price,
            "_cost": cost,
        })
    output.sort(key=lambda r: (r["Estimated (Rs/ha)"] is None, -(r["Estimated (Rs/ha)"] or 0)))
    return output


def predict_yield(
    state: str,
    district: str,
    season: str,
    crop: str,
    rainfall: float,
    normal_rainfall: float,
    rain_scenario: str,
    fertilizer_scenario: str,
    area: float,
    weather: dict[str, float] | None,
) -> dict[str, Any]:
    """Run the existing RandomForest yield prediction and rainfall sensitivity logic."""
    x = pd.DataFrame([{
        "State": state,
        "District": district,
        "Season": season,
        "Crop": crop,
        "Rainfall": float(rainfall),
    }])
    base = float(np.expm1(yield_model.predict(x)[0]))
    final = base * RAIN_FACTOR[rain_scenario] * FERTILIZER_FACTOR[fertilizer_scenario]
    history = yd[
        (yd["State"] == state)
        & (yd["District"] == district)
        & (yd["Crop"] == crop)
    ]

    sensitivity = []
    for rainfall_value in np.linspace(max(50, normal_rainfall * 0.5), normal_rainfall * 1.6, 12):
        xs = x.assign(Rainfall=float(rainfall_value))
        sensitivity.append({
            "Rainfall (mm)": round(rainfall_value),
            "Yield (q/ha)": float(np.expm1(yield_model.predict(xs)[0])),
        })

    return {
        "state": state,
        "district": district,
        "season": season,
        "crop": crop,
        "area": area,
        "base": base,
        "final": final,
        "hist": history,
        "sens": pd.DataFrame(sensitivity),
        "rain": rainfall,
        "w": weather,
        "rain_c": rain_scenario,
        "fert_c": fertilizer_scenario,
    }
