# Pregnancy Loss Predictor — Clinical Decision Support System (CDSS)

A full-stack, explainable AI system for maternal risk stratification. It combines ensemble machine learning with SHAP-based explainability and delivers predictions through a React web interface designed for use at the point of care by obstetric healthcare workers.

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Project Structure](#3-project-structure)
4. [Dataset](#4-dataset)
5. [Clinical Input Parameters](#5-clinical-input-parameters)
6. [Machine Learning Pipeline](#6-machine-learning-pipeline)
7. [Model Performance](#7-model-performance)
8. [Explainability — SHAP Analysis](#8-explainability--shap-analysis)
9. [Installation](#9-installation)
10. [Running the Application](#10-running-the-application)
11. [API Reference](#11-api-reference)
12. [Research Results](#12-research-results)
13. [Technology Stack](#13-technology-stack)
14. [Clinical Disclaimer](#14-clinical-disclaimer)

---

## 1. Overview

Pregnancy loss and adverse maternal outcomes remain a major global health challenge, disproportionately affecting low-resource settings where specialist obstetric care is scarce. This project addresses that gap by providing a **Clinical Decision Support System (CDSS)** that:

- Accepts 11 routine clinical measurements as input
- Produces a binary risk classification (**High / Low**) with calibrated probabilities
- Explains every individual prediction using **SHAP (SHapley Additive exPlanations)** values, showing clinicians exactly which factors are driving the risk score
- Exposes the predictive engine via a **REST API** (FastAPI) and wraps it in an intuitive **React web interface**

The system is designed to be used by non-specialist healthcare workers — midwives, community health officers, and general practitioners — in under-resourced settings where advanced obstetric screening is unavailable.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        React Frontend                        │
│  PatientForm → POST /predict → RiskDashboard + ShapChart     │
│  ModelMetrics → GET /metrics → Performance tables & radar   │
└──────────────────────────┬──────────────────────────────────┘
                           │ HTTP (localhost:8000)
┌──────────────────────────▼──────────────────────────────────┐
│                      FastAPI Backend                         │
│  POST /predict  →  app/model.py → predict()                  │
│  GET  /metrics  →  app/model.py → get_metrics()              │
└──────────────────────────┬──────────────────────────────────┘
                           │ joblib.load()
┌──────────────────────────▼──────────────────────────────────┐
│                     backend/models/                          │
│  model.joblib          Best trained classifier (XGBoost)    │
│  label_encoder.joblib  LabelEncoder (High / Low)            │
│  imputer.joblib        Median imputer for missing values     │
│  shap_explainer.joblib TreeExplainer for SHAP values        │
│  features.json         Ordered feature name list            │
│  metrics.json          5-fold CV evaluation results         │
└──────────────────────────┬──────────────────────────────────┘
                           │ train.py
┌──────────────────────────▼──────────────────────────────────┐
│                   Training Pipeline                          │
│  data/Dataset - Updated.csv  →  Impute  →  Encode           │
│  XGBoost | LightGBM | RandomForest  →  5-fold CV            │
│  Select best by AUC-ROC  →  Refit on full data              │
│  SHAP TreeExplainer  →  Save artefacts + results/           │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Project Structure

```
pregnancy-loss-predictor-AI/
│
├── data/
│   ├── Dataset - Updated.csv                   Primary training dataset (1,205 rows)
│   ├── Maternal Health Risk Data Set.csv        Supplementary dataset (UCI)
│   └── Pregnancy_Risk_Assessment_Monitoring_   PRAMS surveillance statistics
│       System__PRAMS_.csv
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                             FastAPI application entry point
│   │   ├── model.py                            Model loading and prediction logic
│   │   └── schemas.py                          Pydantic request/response schemas
│   ├── models/                                 Trained model artefacts (git-ignored)
│   │   ├── model.joblib
│   │   ├── label_encoder.joblib
│   │   ├── imputer.joblib
│   │   ├── shap_explainer.joblib
│   │   ├── features.json
│   │   └── metrics.json
│   ├── venv/                                   Python virtual environment (git-ignored)
│   ├── train.py                                Full ML training pipeline
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   │   └── client.js                       fetch() wrappers for /predict and /metrics
│   │   ├── components/
│   │   │   ├── PatientForm.jsx                 Clinical input form with info tooltips
│   │   │   ├── RiskDashboard.jsx               Risk badge, confidence gauge, donut chart
│   │   │   ├── ShapChart.jsx                   Horizontal SHAP bar chart
│   │   │   └── ModelMetrics.jsx                Collapsible model performance panel
│   │   ├── App.jsx                             Root layout and state orchestration
│   │   ├── index.css                           Full design system stylesheet
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── results/                                    Research report evidence (auto-generated)
│   ├── evaluation_report.md                    Complete Markdown research report
│   ├── metrics.json                            All evaluation metrics (JSON)
│   ├── classification_report.txt               sklearn classification report
│   ├── model_comparison.csv                    XGBoost / LightGBM / RF comparison table
│   ├── shap_feature_importance.csv             Mean |SHAP| per feature per class
│   ├── roc_curves.png
│   ├── precision_recall_curves.png
│   ├── confusion_matrix.png
│   ├── per_class_metrics.png
│   ├── model_comparison.png
│   ├── feature_distributions.png
│   ├── shap_summary_bar.png
│   └── shap_beeswarm_high.png
│
├── start.bat                                   Launch backend + frontend together
├── start_backend.bat                           Launch backend only
├── start_frontend.bat                          Launch frontend only
└── train_model.bat                             Run the training pipeline
```

---

## 4. Dataset

### Primary Dataset — `Dataset - Updated.csv`

| Property | Value |
|---|---|
| Source | Mendeley Data / UCI ML Repository |
| Rows (after cleaning) | 1,187 |
| Features | 11 clinical variables |
| Target classes | High Risk, Low Risk |
| Missing values | Handled via median imputation |
| Class distribution | High: 474 (39.9%) · Low: 713 (60.1%) |

18 rows with missing target labels were excluded during preprocessing. Remaining missing values in feature columns (max 1.49% for BMI) were filled with the column median using `sklearn.impute.SimpleImputer`.

### Supplementary Datasets

| Dataset | Rows | Purpose |
|---|---|---|
| Maternal Health Risk Data Set.csv | 1,014 | Secondary validation reference (UCI) |
| PRAMS Surveillance CSV | Aggregate | Epidemiological context — prevalence statistics |

---

## 5. Clinical Input Parameters

All 11 parameters are routine measurements collectable without specialist equipment. Each field in the UI includes an **ⓘ** information icon that displays the clinical definition, normal range, and obstetric relevance.

| Parameter | Unit | Normal Range | Clinical Significance |
|---|---|---|---|
| **Age** | years | 15–49 (reproductive) | Age <18 or ≥35 (advanced maternal age) significantly elevates obstetric risk |
| **Systolic Blood Pressure** | mmHg | 90–120 | ≥140 mmHg may indicate pre-eclampsia |
| **Diastolic Blood Pressure** | mmHg | 60–80 | ≥90 mmHg is a diagnostic threshold for gestational hypertension |
| **Blood Sugar (fasting)** | mmol/L | 3.9–5.5 | ≥7.0 indicates diabetes; elevated glucose linked to foetal macrosomia |
| **Body Temperature** | °F | 97.8–99.1 | Fever ≥100.4°F signals infection; associated with foetal distress |
| **BMI** | kg/m² | 18.5–24.9 | ≥30 increases risk of gestational diabetes, hypertension, and C-section |
| **Heart Rate** | bpm | 60–100 | Persistent tachycardia >100 bpm may signal anaemia, infection, or cardiac compromise |
| **Previous Complications** | binary | — | History of miscarriage, preterm birth, or haemorrhage; strongest independent predictor of recurrence |
| **Pre-existing Diabetes** | binary | — | Type 1/2 DM triples risk of congenital anomalies and increases stillbirth risk |
| **Gestational Diabetes** | binary | — | Affects 2–10% of pregnancies; linked to macrosomia, pre-eclampsia, neonatal hypoglycaemia |
| **Mental Health Concern** | binary | — | Perinatal mental health disorders affect 10–20% of pregnant women; linked to adverse birth outcomes |

---

## 6. Machine Learning Pipeline

### Preprocessing

1. **Column standardisation** — raw column names mapped to snake_case identifiers
2. **Target cleaning** — labels normalised to `High` / `Low` (`str.strip().str.capitalize()`)
3. **Row filtering** — 18 rows with null target labels dropped
4. **Median imputation** — `sklearn.impute.SimpleImputer(strategy="median")` applied to all feature columns
5. **Label encoding** — `sklearn.preprocessing.LabelEncoder` (alphabetical: `High=0`, `Low=1`)

### Model Selection

Three ensemble classifiers were trained and evaluated under identical 5-fold stratified cross-validation:

| Model | Hyperparameters |
|---|---|
| **XGBoost** | n_estimators=300, max_depth=6, lr=0.05, subsample=0.8, colsample_bytree=0.8 |
| **LightGBM** | n_estimators=300, max_depth=6, lr=0.05, subsample=0.8, colsample_bytree=0.8 |
| **Random Forest** | n_estimators=300, max_depth=12 |

The model with the highest weighted **AUC-ROC** was selected and refit on the full dataset.

### SHAP Explainability

A `shap.TreeExplainer` is fit on the selected model. At inference time, the explainer computes per-feature SHAP values for the patient's predicted class. These are:

- Sorted by absolute magnitude and displayed as a horizontal bar chart in the UI
- Colour-coded: **red** bars increase the predicted risk, **green** bars decrease it
- Accompanied by a tooltip showing the patient's actual value and the SHAP contribution score

---

## 7. Model Performance

All metrics are computed from **5-fold stratified cross-validation** (no data leakage).

### Model Comparison

| Model | AUC-ROC | Weighted F1 | Accuracy |
|---|---|---|---|
| **XGBoost ★** | **0.9995** | 0.9890 | 0.9890 |
| LightGBM | 0.9993 | 0.9924 | 0.9924 |
| Random Forest | 0.9994 | 0.9891 | 0.9890 |

XGBoost was selected as the best model by AUC-ROC.

### Best Model — Per-Class Metrics

| Class | Sensitivity | Specificity | Precision | F1-Score | Support |
|---|---|---|---|---|---|
| **High Risk** | 98.52% | 99.16% | 98.73% | 98.63% | 474 |
| **Low Risk** | 99.16% | 98.52% | 99.02% | 99.09% | 713 |

### Confusion Matrix

```
                  Predicted High    Predicted Low
Actual High            467               7
Actual Low               6             707
```

- **13 total misclassifications** out of 1,187 patients
- **7 false negatives** (High-risk patients classified as Low) — the clinically critical error type
- **6 false positives** (Low-risk patients classified as High)

---

## 8. Explainability — SHAP Analysis

SHAP values quantify each feature's marginal contribution to a specific prediction, grounded in cooperative game theory. The following table shows mean absolute SHAP values across all patients, ranked by importance:

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | BMI | 1.9407 |
| 2 | Pre-existing Diabetes | 1.5470 |
| 3 | Mental Health Concern | 1.2052 |
| 4 | Heart Rate | 0.9946 |
| 5 | Blood Sugar | 0.9500 |
| 6 | Gestational Diabetes | 0.6729 |
| 7 | Systolic BP | 0.3612 |
| 8 | Previous Complications | 0.3487 |
| 9 | Diastolic BP | 0.3066 |
| 10 | Age | 0.2578 |
| 11 | Body Temperature | 0.1782 |

**Key findings:** BMI is the dominant predictor, followed by pre-existing diabetes and mental health status — highlighting that metabolic and psychological factors outweigh haemodynamic measurements (blood pressure) in this dataset.

Full SHAP plots are saved to the `results/` folder and are visible in the **"Why this prediction?"** panel of the web UI after each assessment.

---

## 9. Installation

### Prerequisites

| Tool | Minimum Version |
|---|---|
| Python | 3.10+ |
| Node.js | 18+ |
| npm | 9+ |

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/pregnancy-loss-predictor-AI.git
cd pregnancy-loss-predictor-AI
```

### Step 2 — Set up the Python virtual environment

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Step 3 — Train the model

This must be run once before starting the backend. It generates all model artefacts in `backend/models/` and all evaluation evidence in `results/`.

```bash
# From the backend/ directory with venv active
python train.py
```

Expected output:
```
Dataset   : 1187 rows × 11 features
Classes   : {'High': 474, 'Low': 713}
XGBoost         AUC=0.9995  F1=0.9890  Acc=0.9890
LightGBM        AUC=0.9993  F1=0.9924  Acc=0.9924
RandomForest    AUC=0.9994  F1=0.9891  Acc=0.9890

Best model: XGBoost
...
Training complete.
```

Alternatively, double-click **`train_model.bat`** on Windows.

### Step 4 — Install frontend dependencies

```bash
cd ../frontend
npm install
```

---

## 10. Running the Application

### Option A — Single launcher (recommended)

Double-click **`start.bat`** from the project root. This opens two terminal windows — one for the backend, one for the frontend.

```
Backend  : http://localhost:8000
Frontend : http://localhost:5173
```

### Option B — Manual

**Terminal 1 — Backend:**
```bash
cd backend
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
uvicorn app.main:app --reload --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

### Using the Application

1. Enter the patient's clinical measurements in the left panel. Hover the **ⓘ** icon next to any field for its definition and normal range.
2. Toggle binary conditions (Previous Complications, Diabetes, Mental Health) using the switches.
3. Click **Assess Risk**.
4. The right panel renders:
   - A colour-coded **risk badge** (High / Low) with confidence percentage
   - A **donut chart** with probability breakdown across classes
   - A **SHAP horizontal bar chart** explaining which features drove the classification and in which direction
5. Expand **"Show Model Performance Metrics"** at the bottom of the left panel to view cross-validation results, per-class statistics, and a model comparison table.

---

## 11. API Reference

The backend exposes two endpoints. Interactive documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

### `POST /predict`

Accepts patient data and returns a risk classification with SHAP explanations.

**Request body:**

```json
{
  "age": 32,
  "systolic_bp": 145,
  "diastolic_bp": 95,
  "blood_sugar": 9.2,
  "body_temp": 98.6,
  "bmi": 31.5,
  "prev_complications": 1,
  "preexisting_diabetes": 0,
  "gestational_diabetes": 1,
  "mental_health": 0,
  "heart_rate": 98
}
```

**Response:**

```json
{
  "risk_level": "High",
  "confidence": 0.9987,
  "probabilities": {
    "High": 0.9987,
    "Low": 0.0013
  },
  "shap_values": [
    {
      "feature": "bmi",
      "display_name": "BMI",
      "value": 31.5,
      "shap_value": 2.1843
    },
    {
      "feature": "gestational_diabetes",
      "display_name": "Gestational Diabetes",
      "value": 1.0,
      "shap_value": 0.9214
    }
  ]
}
```

| Field | Type | Description |
|---|---|---|
| `risk_level` | string | `"High"` or `"Low"` |
| `confidence` | float | Probability of the predicted class (0–1) |
| `probabilities` | object | Probability for every class |
| `shap_values` | array | All features sorted by \|SHAP\| descending |
| `shap_value` | float | Positive = increases risk · Negative = decreases risk |

### `GET /metrics`

Returns the full cross-validation evaluation results for the trained model.

**Response:**

```json
{
  "model": "XGBoost",
  "accuracy": 0.989,
  "weighted_f1": 0.989,
  "weighted_auc": 0.9995,
  "classes": ["High", "Low"],
  "per_class": {
    "High": { "sensitivity": 0.9852, "specificity": 0.9916, "precision": 0.9873, "f1": 0.9863, "support": 474 },
    "Low":  { "sensitivity": 0.9916, "specificity": 0.9852, "precision": 0.9902, "f1": 0.9909, "support": 713 }
  },
  "all_models": {
    "XGBoost":     { "auc": 0.9995, "f1": 0.989,  "accuracy": 0.989  },
    "LightGBM":    { "auc": 0.9993, "f1": 0.9924, "accuracy": 0.9924 },
    "RandomForest":{ "auc": 0.9994, "f1": 0.9891, "accuracy": 0.989  }
  }
}
```

---

## 12. Research Results

All evaluation evidence is auto-generated by `train.py` into the `results/` folder. This folder is committed to version control and serves as the primary evidence base for the research report.

| File | Contents |
|---|---|
| `evaluation_report.md` | Complete self-contained Markdown research report |
| `metrics.json` | Machine-readable metrics for all models and classes |
| `classification_report.txt` | sklearn classification report + raw confusion matrix |
| `model_comparison.csv` | AUC / F1 / Accuracy table across all three models |
| `shap_feature_importance.csv` | Mean \|SHAP\| per feature per risk class |
| `roc_curves.png` | ROC curves per class with AUC annotations |
| `precision_recall_curves.png` | P-R curves with average precision scores |
| `confusion_matrix.png` | Colour-coded confusion matrix |
| `per_class_metrics.png` | Grouped bar chart: Sensitivity, Specificity, Precision, F1 |
| `model_comparison.png` | Side-by-side model comparison bar chart |
| `feature_distributions.png` | Feature histograms stratified by risk class |
| `shap_summary_bar.png` | Global feature importance (mean \|SHAP\| across all patients) |
| `shap_beeswarm_high.png` | SHAP beeswarm — per-patient contributions for High-risk class |

---

## 13. Technology Stack

### Backend

| Library | Version | Purpose |
|---|---|---|
| FastAPI | 0.115 | REST API framework |
| Uvicorn | 0.34 | ASGI server |
| XGBoost | 2.1 | Primary classifier |
| LightGBM | 4.6 | Candidate classifier |
| scikit-learn | 1.6 | Preprocessing, RF, evaluation metrics |
| SHAP | 0.47 | Explainability (TreeExplainer) |
| pandas | 2.2 | Data manipulation |
| NumPy | 2.2 | Numerical operations |
| Matplotlib | 3.10 | Result plots |
| joblib | 1.4 | Model serialisation |
| Pydantic | v2 | Request/response validation |

### Frontend

| Library | Version | Purpose |
|---|---|---|
| React | 19 | UI framework |
| Vite | 8 | Build tool and dev server |
| Recharts | 2.x | Donut chart, SHAP bar chart, radar chart |
| lucide-react | — | Icon set |

---

## 14. Clinical Disclaimer

> **This system is a research prototype intended to assist — not replace — clinical judgement.**
>
> All risk classifications and SHAP explanations produced by this tool are probabilistic outputs from a machine learning model trained on a limited dataset. They must be interpreted by a qualified obstetric healthcare professional in the context of the full clinical picture before any clinical decision is made.
>
> This tool has not been validated in a prospective clinical trial and is not approved as a medical device under any regulatory framework. It should not be used as the sole basis for diagnosis, treatment, or clinical management decisions.

---

*Built as part of a research programme on AI-assisted maternal health screening in under-resourced settings.*
