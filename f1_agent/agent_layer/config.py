"""Settings matched to the real F1-Strategy-Intelligence models."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PIT_MODEL_PATH = ROOT / "models" / "pit_classifier_xgboost_v2.pkl"
TIRE_MODEL_PATH = ROOT / "models" / "tire_recommendation_xgboost.pkl"

# Exact training columns (read from your models), same order
FEATURES = [
    "LapNumber", "LapsRemaining", "TyreLife", "LapsSincePit", "StintNumber",
    "RacePhase", "CompoundCode", "LapTimeRolling", "Degradation",
    "DegradationRolling", "PaceTrend", "DeltaToRollingAvg",
    "CompoundDegradation", "Position", "GapAhead", "GapBehind",
    "TrackTemp", "AirTemp", "Humidity", "Rainfall",
]

# Names used by the what-if parser
TIRE_AGE_FEATURE = "TyreLife"
RAIN_FEATURE = "Rainfall"          # FastF1 flag: 0 = dry, 1 = rain

# TODO(check in your training code): tire model outputs classes 0/1/2.
# Put the compound names in the order of your encoding (class 0, 1, 2).
# Current GUESS: 0=Soft, 1=Medium, 2=Hard
TIRE_CLASSES = ["Soft", "Medium", "Hard"]

# Demo state for tests and the Streamlit tab (edit freely)
DEFAULT_STATE = {
    "LapNumber": 28, "LapsRemaining": 30, "TyreLife": 22, "LapsSincePit": 22,
    "StintNumber": 1, "RacePhase": 1, "CompoundCode": 1,
    "LapTimeRolling": 92.5, "Degradation": 0.08, "DegradationRolling": 0.07,
    "PaceTrend": 0.05, "DeltaToRollingAvg": 0.2, "CompoundDegradation": 0.08,
    "Position": 4, "GapAhead": 1.8, "GapBehind": 4.5,
    "TrackTemp": 38.0, "AirTemp": 26.0, "Humidity": 55.0, "Rainfall": 0,
}

# Local LLM (Ollama: free, no login). Pull first: `ollama pull qwen2.5:3b`
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:3b"
MAX_STEPS = 5
