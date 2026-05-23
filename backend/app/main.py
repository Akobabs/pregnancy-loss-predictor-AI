from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import traceback

from .schemas import PatientInput, PredictionResponse, MetricsResponse, ShapEntry
from . import model as ml


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml.load_artefacts()
    yield


app = FastAPI(
    title="Pregnancy Loss Predictor – CDSS API",
    description="Clinical Decision Support System for maternal risk stratification.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "service": "Pregnancy Loss Predictor API"}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    try:
        result = ml.predict(patient.model_dump())
    except Exception:
        raise HTTPException(status_code=500, detail=traceback.format_exc())

    return PredictionResponse(
        risk_level    = result["risk_level"],
        probabilities = result["probabilities"],
        shap_values   = [ShapEntry(**e) for e in result["shap_values"]],
        confidence    = result["confidence"],
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    try:
        data = ml.get_metrics()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model not trained yet. Run backend/train.py first.",
        )
    return MetricsResponse(**data)
