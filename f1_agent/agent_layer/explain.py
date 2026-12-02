"""SHAP explanations for the XGBoost models (free, no login)."""
import numpy as np
from .config import FEATURES
from .models import load_models, to_frame


def _top_features(values, state: dict, k: int = 3) -> list:
    order = np.argsort(-np.abs(values))[:k]
    return [{
        "feature": FEATURES[i],
        "value": state[FEATURES[i]],
        "impact": round(float(values[i]), 3),
        "direction": "raises" if values[i] > 0 else "lowers",
    } for i in order]


def explain(which: str, state: dict, k: int = 3) -> dict:
    pit, tire = load_models()
    model = pit if which == "pit" else tire
    df = to_frame(state)
    try:
        import shap
        sv = shap.TreeExplainer(model).shap_values(df)
        if which == "tire":
            cls = int(model.predict_proba(df)[0].argmax())
            if isinstance(sv, list):
                vals = np.asarray(sv[cls])[0]
            else:
                sv = np.asarray(sv)
                vals = sv[0, :, cls] if sv.ndim == 3 else sv[0]
        else:
            vals = np.asarray(sv[1])[0] if isinstance(sv, list) else np.asarray(sv)[0]
        return {"method": "shap", "top_features": _top_features(vals, state, k)}
    except Exception:
        # graceful fallback: global importances (still free, still works on Render)
        imp = np.asarray(model.feature_importances_)
        return {"method": "feature_importance", "top_features": [
            {"feature": FEATURES[i], "value": state[FEATURES[i]],
             "impact": round(float(imp[i]), 3), "direction": "matters"}
            for i in np.argsort(-imp)[:k]]}
