"""Apply the trained Random Forest to complete wearable readings."""

from functools import lru_cache
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from flask import current_app

import config


def load_forest():
    return _load_forest(config.PATIENT_FOREST_PATH)


@lru_cache(maxsize=2)
def _load_forest(path):
    try:
        bundle = joblib.load(path)
        if bundle["sklearn_version"] != sklearn.__version__:
            raise ValueError("Incompatible scikit-learn version")
        regressor = bundle["regressor"]
        regressor.n_jobs = 1
        return regressor, bundle["features"]
    except (OSError, EOFError, ImportError, ValueError, KeyError, AttributeError):
        current_app.logger.exception("Random Forest pain model could not be loaded")
        return None


def score_readings(rows):
    """Project one model score per packet without falling back to the firmware score."""
    for row in rows:
        row["pain_index"] = None
        row["pain_index_basis"] = None
        for field in ("vas_score", "pain_status", "assessment_label"):
            row.pop(field, None)
        if "button_event" in row:
            row["button_event"]["measurements"]["pain_index"] = None

    candidates = [row for row in rows if row.get("finger_detected") is True]
    if not candidates:
        return rows
    forest = load_forest()
    if forest is None:
        return rows

    _score(candidates, forest, "full")
    missing_hrv = [row for row in candidates if row.get("hrv_rmssd") is None and row["pain_index"] is None]
    if missing_hrv:
        fallback_path = Path(config.PATIENT_FOREST_PATH).with_name("patient_pain_without_hrv.joblib")
        fallback = _load_forest(fallback_path)
        if fallback is not None:
            _score(missing_hrv, fallback, "without_hrv")
    return rows


def _score(candidates, forest, basis):
    regressor, features = forest
    complete = [row for row in candidates if all(
        isinstance(row.get(field), (int, float)) and isfinite(row[field]) for field in features
    )]
    if complete:
        inputs = pd.DataFrame.from_records(complete, columns=features)
        for row, estimate in zip(complete, regressor.predict(inputs)):
            row["pain_index"] = round(float(estimate), 1)
            row["pain_index_basis"] = basis
            if "button_event" in row:
                row["button_event"]["measurements"]["pain_index"] = row["pain_index"]
