"""TEST ONLY (sandbox): fake models with the real 20 columns. Not needed on your PC."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import joblib, numpy as np, pandas as pd
from xgboost import XGBClassifier
from agent_layer.config import FEATURES, PIT_MODEL_PATH, TIRE_MODEL_PATH
rng = np.random.default_rng(0); n = 3000
X = pd.DataFrame(rng.uniform(0, 40, (n, len(FEATURES))), columns=FEATURES)
X["Rainfall"] = rng.integers(0, 2, n)
pit_y = ((X.TyreLife > 20) | (X.Rainfall == 1)).astype(int)
tire_y = np.where(X.Rainfall == 1, 2, np.where(X.LapsRemaining > 25, 0, 1))
joblib.dump(XGBClassifier(n_estimators=50, max_depth=3).fit(X, pit_y), PIT_MODEL_PATH)
joblib.dump(XGBClassifier(n_estimators=50, max_depth=3).fit(X, tire_y), TIRE_MODEL_PATH)
print("dummy ok")
