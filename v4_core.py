"""Shared model factory. The CPU demo uses small forests."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

CLASSES = {"RF": RandomForestRegressor, "XGBoost": XGBRegressor, "LightGBM": LGBMRegressor}


def agb_boundaries(y):
    cuts = np.unique(np.quantile(y, [1/3, 2/3]))
    return cuts[(cuts > np.min(y)) & (cuts < np.max(y))]


def settings(region, demo=False):
    def restore(d):
        return float(d["__float__"]) if set(d) == {"__float__"} else d
    path = Path(__file__).parent / "config" / (region + ".json")
    return json.loads(path.read_text(), object_hook=restore)


def make_regressor(name, jobs, devices, n_estimators=100, random_state=42, changes=None):
    kw = devices["params"][name].copy()
    kw.update(n_jobs=jobs, random_state=random_state,
              n_estimators=4 if devices["demo"] else n_estimators)
    if name == "XGBoost":
        kw["device"] = devices[name]
    kw.update(changes or {})
    return CLASSES[name](**kw)


def verify_fitted_device(model, name, devices):
    if name == "XGBoost":
        used = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
        if used.split(":")[0] != devices[name]:
            raise RuntimeError("XGBoost did not use the requested device")
    if name == "LightGBM" and model.booster_.params.get("device_type", "cpu") != "cpu":
        raise RuntimeError("Unexpected LightGBM backend")
