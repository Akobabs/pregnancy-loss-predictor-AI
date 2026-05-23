"""
Loads trained model artefacts from backend/models/ at startup and
exposes a single predict() function used by the API layer.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

_model     = None
_le        = None
_imputer   = None
_explainer = None
_features  = None

FEATURE_DISPLAY = {
    "age":                  "Age (years)",
    "systolic_bp":          "Systolic BP (mmHg)",
    "diastolic_bp":         "Diastolic BP (mmHg)",
    "blood_sugar":          "Blood Sugar (mmol/L)",
    "body_temp":            "Body Temperature (°F)",
    "bmi":                  "BMI",
    "prev_complications":   "Previous Complications",
    "preexisting_diabetes": "Pre-existing Diabetes",
    "gestational_diabetes": "Gestational Diabetes",
    "mental_health":        "Mental Health Concern",
    "heart_rate":           "Heart Rate (bpm)",
}


def load_artefacts():
    global _model, _le, _imputer, _explainer, _features
    _model     = joblib.load(os.path.join(MODELS_DIR, "model.joblib"))
    _le        = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    _imputer   = joblib.load(os.path.join(MODELS_DIR, "imputer.joblib"))
    _explainer = joblib.load(os.path.join(MODELS_DIR, "shap_explainer.joblib"))
    with open(os.path.join(MODELS_DIR, "features.json")) as f:
        _features = json.load(f)


def predict(patient_dict: dict) -> dict:
    row = pd.DataFrame([{feat: patient_dict[feat] for feat in _features}])
    row_imp = pd.DataFrame(_imputer.transform(row), columns=_features)

    proba   = _model.predict_proba(row_imp)[0]
    pred_idx = int(np.argmax(proba))
    risk_level = _le.inverse_transform([pred_idx])[0]

    probabilities = {cls: round(float(p), 4) for cls, p in zip(_le.classes_, proba)}

    # SHAP for the predicted class
    shap_vals = _explainer.shap_values(row_imp)
    # shap_vals is list[ndarray(1, n_features)] for multi-class tree models
    if isinstance(shap_vals, list):
        class_shap = shap_vals[pred_idx][0]
    else:
        class_shap = shap_vals[0]

    shap_entries = [
        {
            "feature":      feat,
            "display_name": FEATURE_DISPLAY.get(feat, feat),
            "value":        round(float(row_imp.iloc[0][feat]), 4),
            "shap_value":   round(float(sv), 6),
        }
        for feat, sv in zip(_features, class_shap)
    ]
    # Sort by |shap_value| descending
    shap_entries.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    return {
        "risk_level":    risk_level,
        "probabilities": probabilities,
        "shap_values":   shap_entries,
        "confidence":    round(float(proba[pred_idx]), 4),
    }


def get_metrics() -> dict:
    with open(os.path.join(MODELS_DIR, "metrics.json")) as f:
        return json.load(f)
