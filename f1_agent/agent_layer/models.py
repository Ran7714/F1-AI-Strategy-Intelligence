"""Thin wrappers around your EXISTING models. Models themselves are unchanged."""
from functools import lru_cache
import joblib
import pandas as pd
from .config import PIT_MODEL_PATH, TIRE_MODEL_PATH, FEATURES, TIRE_CLASSES


@lru_cache(maxsize=1)
def load_models():
    return joblib.load(PIT_MODEL_PATH), joblib.load(TIRE_MODEL_PATH)


def to_frame(state: dict) -> pd.DataFrame:
    missing = [f for f in FEATURES if f not in state]
    if missing:
        raise ValueError(f"State is missing features: {missing}")
    return pd.DataFrame([[state[f] for f in FEATURES]], columns=FEATURES)


def tire_labels(model) -> list:
    classes = list(model.classes_)
    if all(isinstance(c, str) for c in classes):
        return classes
    return [TIRE_CLASSES[int(c)] for c in classes]


def pit_probability(state: dict) -> float:
    pit, _ = load_models()
    return float(pit.predict_proba(to_frame(state))[0][1])


def tire_recommendation(state: dict) -> dict:
    _, tire = load_models()
    proba = tire.predict_proba(to_frame(state))[0]
    labels = tire_labels(tire)
    best = int(proba.argmax())
    return {
        "compound": labels[best],
        "confidence": round(float(proba[best]), 3),
        "all": {labels[i]: round(float(p), 3) for i, p in enumerate(proba)},
    }
