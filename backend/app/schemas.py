from pydantic import BaseModel, Field
from typing import Dict, List


class PatientInput(BaseModel):
    age: float = Field(..., ge=10, le=60, description="Patient age in years")
    systolic_bp: float = Field(..., ge=60, le=200, description="Systolic blood pressure (mmHg)")
    diastolic_bp: float = Field(..., ge=40, le=130, description="Diastolic blood pressure (mmHg)")
    blood_sugar: float = Field(..., ge=3.0, le=30.0, description="Blood glucose (mmol/L)")
    body_temp: float = Field(..., ge=95.0, le=105.0, description="Body temperature (°F)")
    bmi: float = Field(..., ge=10.0, le=60.0, description="Body Mass Index")
    prev_complications: int = Field(..., ge=0, le=1, description="Previous obstetric complications (0/1)")
    preexisting_diabetes: int = Field(..., ge=0, le=1, description="Pre-existing diabetes (0/1)")
    gestational_diabetes: int = Field(..., ge=0, le=1, description="Gestational diabetes (0/1)")
    mental_health: int = Field(..., ge=0, le=1, description="Mental health concern (0/1)")
    heart_rate: float = Field(..., ge=40, le=200, description="Heart rate (bpm)")


class ShapEntry(BaseModel):
    feature: str
    display_name: str
    value: float       # patient's actual value
    shap_value: float  # contribution toward predicted class


class PredictionResponse(BaseModel):
    risk_level: str                          # High / Mid / Low
    probabilities: Dict[str, float]          # {"High": 0.7, "Mid": 0.2, "Low": 0.1}
    shap_values: List[ShapEntry]             # top contributing features
    confidence: float                        # probability of predicted class


class MetricsResponse(BaseModel):
    model: str
    accuracy: float
    weighted_f1: float
    weighted_auc: float
    classes: List[str]
    per_class: Dict[str, Dict[str, float]]
    all_models: Dict[str, Dict[str, float]]
