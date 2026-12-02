"""The 5 tools the agent can call. Each wraps your existing models/SHAP."""
import json
from .config import FEATURES
from . import models, explain as xai


class ToolBox:
    """Holds the current race state for one conversation and exposes the tools."""

    def __init__(self, state: dict):
        self.state = dict(state)

    # ---- tools -------------------------------------------------------------
    def get_race_state(self) -> dict:
        return dict(self.state)

    def predict_pit_probability(self) -> dict:
        return {"pit_probability_next_3_laps": round(models.pit_probability(self.state), 3)}

    def recommend_tire(self) -> dict:
        return models.tire_recommendation(self.state)

    def simulate_scenario(self, changes: dict) -> dict:
        bad = [k for k in changes if k not in FEATURES]
        if bad:
            return {"error": f"Unknown features {bad}. Valid: {FEATURES}"}
        new_state = {**self.state, **{k: float(v) for k, v in changes.items()}}
        before = {"pit_probability": round(models.pit_probability(self.state), 3),
                  "tire": models.tire_recommendation(self.state)["compound"]}
        after_tire = models.tire_recommendation(new_state)
        after = {"pit_probability": round(models.pit_probability(new_state), 3),
                 "tire": after_tire["compound"], "tire_confidence": after_tire["confidence"]}
        return {"changes_applied": changes, "before": before, "after": after}

    def explain_prediction(self, model: str = "pit") -> dict:
        if model not in ("pit", "tire"):
            return {"error": "model must be 'pit' or 'tire'"}
        return xai.explain(model, self.state)

    # ---- dispatcher --------------------------------------------------------
    def call(self, name: str, args: dict | None = None) -> dict:
        args = args or {}
        fn = getattr(self, name, None)
        if name.startswith("_") or name == "call" or not callable(fn):
            return {"error": f"Unknown tool '{name}'"}
        try:
            return fn(**args)
        except Exception as e:  # never crash the agent loop; let the LLM see the error
            return {"error": f"{type(e).__name__}: {e}"}


def _fn(name, desc, props=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}


TOOL_SCHEMAS = [
    _fn("get_race_state", "Get the current race state: lap, tire age, gaps, weather, position."),
    _fn("predict_pit_probability", "Probability (0-1) the driver pits within the next 3 laps."),
    _fn("recommend_tire", "Recommend the next tire compound with confidence."),
    _fn("simulate_scenario",
        "What-if: change race features (e.g. rain_probability, tire_age) and compare "
        "pit probability and tire recommendation before vs after.",
        {"changes": {"type": "object",
                     "description": f"Feature->new value. Valid features: {FEATURES}"}},
        ["changes"]),
    _fn("explain_prediction", "SHAP: which features drove the prediction.",
        {"model": {"type": "string", "enum": ["pit", "tire"]}}),
]
