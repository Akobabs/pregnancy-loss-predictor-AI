"""
Model training pipeline for the Pregnancy Loss Predictor CDSS.
Dataset: Dataset - Updated.csv (1205 records, 11 features + target).
Models : XGBoost, LightGBM, Random Forest (5-fold stratified CV).
Outputs artefacts to  backend/models/  (used by the API)
         and results  to  results/       (research report evidence).
"""

import os, json, warnings, datetime
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, precision_recall_curve,
    average_precision_score,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "..", "data", "Dataset - Updated.csv")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")

for d in (MODELS_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

RUN_TIMESTAMP = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ── 1. Load & clean ──────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

COL_MAP = {
    "Age": "age",
    "Systolic BP": "systolic_bp",
    "Diastolic": "diastolic_bp",
    "BS": "blood_sugar",
    "Body Temp": "body_temp",
    "BMI": "bmi",
    "Previous Complications": "prev_complications",
    "Preexisting Diabetes": "preexisting_diabetes",
    "Gestational Diabetes": "gestational_diabetes",
    "Mental Health": "mental_health",
    "Heart Rate": "heart_rate",
    "Risk Level": "risk_level",
}
df.rename(columns=COL_MAP, inplace=True)

FEATURES = [
    "age", "systolic_bp", "diastolic_bp", "blood_sugar",
    "body_temp", "bmi", "prev_complications", "preexisting_diabetes",
    "gestational_diabetes", "mental_health", "heart_rate",
]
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
TARGET = "risk_level"

df[TARGET] = df[TARGET].str.strip().str.capitalize()
df = df.dropna(subset=[TARGET])   # drop 18 rows with missing target label
X    = df[FEATURES]
y_raw = df[TARGET]

le = LabelEncoder()
y  = le.fit_transform(y_raw)           # alphabetical: 0=High 1=Low 2=Mid

imputer = SimpleImputer(strategy="median")
X_imp   = pd.DataFrame(imputer.fit_transform(X), columns=FEATURES)

n_classes = len(le.classes_)
class_dist = dict(zip(le.classes_, np.bincount(y)))

print(f"Dataset   : {X_imp.shape[0]} rows × {X_imp.shape[1]} features")
print(f"Classes   : {class_dist}")
print(f"Missing % : {X.isnull().mean().mul(100).round(2).to_dict()}")

# ── 2. Candidate models ───────────────────────────────────────────────────────
candidates = {
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="mlogloss",
        random_state=42, n_jobs=-1,
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1,
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=12,
        random_state=42, n_jobs=-1,
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── 3. Cross-validated evaluation ─────────────────────────────────────────────
IS_BINARY = (n_classes == 2)

results = {}
for name, clf in candidates.items():
    proba = cross_val_predict(clf, X_imp, y, cv=cv, method="predict_proba")
    preds = proba.argmax(axis=1)
    acc = accuracy_score(y, preds)
    f1  = f1_score(y, preds, average="weighted")
    if IS_BINARY:
        auc = roc_auc_score(y, proba[:, 1])
    else:
        auc = roc_auc_score(y, proba, multi_class="ovr", average="weighted")
    results[name] = {"accuracy": acc, "f1": f1, "auc": auc, "proba": proba, "preds": preds}
    print(f"{name:14s}  AUC={auc:.4f}  F1={f1:.4f}  Acc={acc:.4f}")

# ── 4. Select best & refit ────────────────────────────────────────────────────
best_name = max(results, key=lambda n: results[n]["auc"])
best_clf  = candidates[best_name]
print(f"\nBest model: {best_name}")
best_clf.fit(X_imp, y)

best_preds = results[best_name]["preds"]
best_proba = results[best_name]["proba"]

report_dict = classification_report(
    y, best_preds, target_names=le.classes_, output_dict=True
)
report_str = classification_report(y, best_preds, target_names=le.classes_)
cm = confusion_matrix(y, best_preds)

# Per-class sensitivity / specificity
per_class = {}
for i, cls in enumerate(le.classes_):
    tp = cm[i, i]
    fn = cm[i, :].sum() - tp
    fp = cm[:, i].sum() - tp
    tn = cm.sum() - tp - fn - fp
    per_class[cls] = {
        "sensitivity": round(float(tp / (tp + fn)) if (tp + fn) > 0 else 0, 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0, 4),
        "precision":   round(report_dict[cls]["precision"], 4),
        "recall":      round(report_dict[cls]["recall"], 4),
        "f1":          round(report_dict[cls]["f1-score"], 4),
        "support":     int(report_dict[cls]["support"]),
    }

overall_metrics = {
    "model":        best_name,
    "run_date":     RUN_TIMESTAMP,
    "dataset_rows": int(X_imp.shape[0]),
    "n_features":   int(X_imp.shape[1]),
    "class_distribution": {k: int(v) for k, v in class_dist.items()},
    "cv_folds":     5,
    "accuracy":     round(results[best_name]["accuracy"], 4),
    "weighted_f1":  round(results[best_name]["f1"], 4),
    "weighted_auc": round(results[best_name]["auc"], 4),
    "classes":      list(le.classes_),
    "per_class":    per_class,
    "all_models": {
        n: {k: round(v, 4) for k, v in m.items() if k not in ("proba", "preds")}
        for n, m in results.items()
    },
}

# ─────────────────────────────────────────────────────────────────────────────
#  RESULTS FOLDER  – all plots and tables for the research report
# ─────────────────────────────────────────────────────────────────────────────

ALL_CLASS_COLORS = {"High": "#e74c3c", "Low": "#27ae60", "Mid": "#f39c12"}
CLASS_COLORS = {cls: ALL_CLASS_COLORS.get(cls, "#5c67f2") for cls in le.classes_}
y_bin = label_binarize(y, classes=range(n_classes))
# For binary, label_binarize returns shape (n,1); expand to (n,2) for consistency
if IS_BINARY:
    y_bin = np.hstack([1 - y_bin, y_bin])

# ── R1. ROC curves (one subplot per class) ───────────────────────────────────
fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 4.5), sharey=True)
for i, cls in enumerate(le.classes_):
    fpr, tpr, _ = roc_curve(y_bin[:, i], best_proba[:, i])
    auc_val      = roc_auc_score(y_bin[:, i], best_proba[:, i])
    ax = axes[i]
    ax.plot(fpr, tpr, color=CLASS_COLORS[cls], lw=2.2,
            label=f"AUC = {auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=.5)
    ax.fill_between(fpr, tpr, alpha=.08, color=CLASS_COLORS[cls])
    ax.set(title=f"ROC – {cls} Risk", xlabel="False Positive Rate",
           ylabel="True Positive Rate" if i == 0 else "")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=.3)
plt.suptitle(f"ROC Curves – {best_name} (5-fold CV)", fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: roc_curves.png")

# ── R2. Precision-Recall curves ──────────────────────────────────────────────
fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 4.5), sharey=True)
for i, cls in enumerate(le.classes_):
    prec, rec, _ = precision_recall_curve(y_bin[:, i], best_proba[:, i])
    ap = average_precision_score(y_bin[:, i], best_proba[:, i])
    ax = axes[i]
    ax.plot(rec, prec, color=CLASS_COLORS[cls], lw=2.2, label=f"AP = {ap:.3f}")
    ax.fill_between(rec, prec, alpha=.08, color=CLASS_COLORS[cls])
    baseline = y_bin[:, i].mean()
    ax.axhline(baseline, color="gray", linestyle="--", lw=1, label=f"Baseline = {baseline:.2f}")
    ax.set(title=f"P-R – {cls} Risk", xlabel="Recall",
           ylabel="Precision" if i == 0 else "", xlim=[0, 1], ylim=[0, 1.05])
    ax.legend(fontsize=9)
    ax.grid(alpha=.3)
plt.suptitle(f"Precision-Recall Curves – {best_name} (5-fold CV)", fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "precision_recall_curves.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: precision_recall_curves.png")

# ── R3. Confusion matrix ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 4.5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
ax.set_title(f"Confusion Matrix – {best_name}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: confusion_matrix.png")

# ── R4. Per-class metrics bar chart ─────────────────────────────────────────
metrics_to_plot = ["sensitivity", "specificity", "precision", "f1"]
metric_labels   = ["Sensitivity", "Specificity", "Precision", "F1-Score"]
x = np.arange(len(le.classes_))
width = 0.18

fig, ax = plt.subplots(figsize=(9, 5))
for j, (m, label) in enumerate(zip(metrics_to_plot, metric_labels)):
    vals = [per_class[cls][m] for cls in le.classes_]
    bars = ax.bar(x + j * width, vals, width, label=label)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

ax.set(xticks=x + width * 1.5, xticklabels=le.classes_,
       ylim=[0, 1.12], xlabel="Risk Class", ylabel="Score",
       title=f"Per-Class Evaluation Metrics – {best_name}")
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "per_class_metrics.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: per_class_metrics.png")

# ── R5. Model comparison bar chart ───────────────────────────────────────────
compare_df = pd.DataFrame([
    {"Model": n, "AUC": m["auc"], "F1": m["f1"], "Accuracy": m["accuracy"]}
    for n, m in overall_metrics["all_models"].items()
]).set_index("Model")

fig, ax = plt.subplots(figsize=(7, 4))
compare_df.plot(kind="bar", ax=ax, colormap="Set2", edgecolor="white", rot=0)
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
ax.set(ylim=[0, 1.12], title="Model Comparison (5-fold Stratified CV)",
       ylabel="Score", xlabel="")
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: model_comparison.png")

# ── R6. Feature distribution by risk class ───────────────────────────────────
continuous_feats = ["age", "systolic_bp", "diastolic_bp", "blood_sugar",
                    "body_temp", "bmi", "heart_rate"]
df_plot = X_imp.copy()
df_plot["Risk Level"] = le.inverse_transform(y)

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()
for idx, feat in enumerate(continuous_feats):
    ax = axes[idx]
    for cls, color in CLASS_COLORS.items():
        subset = df_plot[df_plot["Risk Level"] == cls][feat]
        ax.hist(subset, bins=20, alpha=0.55, label=cls, color=color, edgecolor="white")
    ax.set(title=FEATURE_DISPLAY[feat], xlabel="", ylabel="Count" if idx % 4 == 0 else "")
    ax.legend(fontsize=7)
    ax.grid(alpha=.25)
axes[-1].set_visible(False)
plt.suptitle("Feature Distributions by Risk Class", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "feature_distributions.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: feature_distributions.png")

# ── R7. SHAP analysis ─────────────────────────────────────────────────────────
print("Computing SHAP values…")
explainer  = shap.TreeExplainer(best_clf)
shap_vals  = explainer.shap_values(X_imp)     # list of [n_samples, n_features] per class

X_display = X_imp.rename(columns=FEATURE_DISPLAY)

# R7a. SHAP summary bar (mean |SHAP| across all classes)
shap.summary_plot(shap_vals, X_display, plot_type="bar", show=False,
                  color=list(CLASS_COLORS.values()))
plt.title(f"SHAP Feature Importance – {best_name}", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "shap_summary_bar.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: shap_summary_bar.png")

# R7b. SHAP beeswarm — handle binary (single matrix) vs multi-class (list)
if isinstance(shap_vals, list):
    high_idx   = list(le.classes_).index("High")
    beeswarm_sv = shap_vals[high_idx]
    beeswarm_title = f"SHAP Beeswarm – High Risk Class ({best_name})"
else:
    # Binary: single matrix — positive direction = class index 1 (Low)
    # Negate so positive SHAP = increases High risk
    high_idx_bin = list(le.classes_).index("High")
    beeswarm_sv = shap_vals if high_idx_bin == 1 else -shap_vals
    beeswarm_title = f"SHAP Beeswarm – High Risk (positive = ↑ risk) ({best_name})"

shap.summary_plot(beeswarm_sv, X_display, show=False, max_display=11)
plt.title(beeswarm_title, fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "shap_beeswarm_high.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: shap_beeswarm_high.png")

# R7c. Mean |SHAP| table (all classes)
mean_shap_per_class = {}
for i, cls in enumerate(le.classes_):
    if isinstance(shap_vals, list):
        sv = shap_vals[i]
    else:
        sv = shap_vals  # single matrix for binary
    mean_shap_per_class[cls] = np.abs(sv).mean(axis=0)

shap_df = pd.DataFrame(mean_shap_per_class, index=FEATURES).rename(
    index=FEATURE_DISPLAY
)
shap_df["Mean |SHAP| (all classes)"] = shap_df.mean(axis=1)
shap_df = shap_df.sort_values("Mean |SHAP| (all classes)", ascending=False).round(5)
shap_df.to_csv(os.path.join(RESULTS_DIR, "shap_feature_importance.csv"))
print("Saved: shap_feature_importance.csv")

# ── R8. Model comparison CSV ──────────────────────────────────────────────────
compare_df.reset_index().round(4).to_csv(
    os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False
)
print("Saved: model_comparison.csv")

# ── R9. Full classification report text ──────────────────────────────────────
with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
    f.write(f"Pregnancy Risk Predictor CDSS – Classification Report\n")
    f.write(f"Run date : {RUN_TIMESTAMP}\n")
    f.write(f"Model    : {best_name}\n")
    f.write(f"CV folds : 5-fold Stratified\n")
    f.write("=" * 52 + "\n\n")
    f.write(report_str)
    f.write("\n\nConfusion Matrix (rows=actual, cols=predicted):\n")
    f.write(f"Classes: {list(le.classes_)}\n\n")
    cm_str = "\n".join(["  " + "\t".join(map(str, row)) for row in cm])
    f.write(cm_str + "\n")
print("Saved: classification_report.txt")

# ── R10. Metrics JSON for research ───────────────────────────────────────────
with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
    json.dump(overall_metrics, f, indent=2)
print("Saved: metrics.json")

# ── R11. Markdown research report ────────────────────────────────────────────
md_lines = [
    "# Pregnancy Loss Predictor CDSS – Evaluation Report",
    "",
    f"**Generated:** {RUN_TIMESTAMP}  ",
    f"**Best model:** {best_name}  ",
    f"**Dataset:** {X_imp.shape[0]} patients, {X_imp.shape[1]} features  ",
    f"**Validation:** 5-fold Stratified Cross-Validation  ",
    "",
    "---",
    "",
    "## 1. Dataset Summary",
    "",
    f"| Class | Count | % |",
    "| --- | --- | --- |",
]
for cls, cnt in class_dist.items():
    pct = round(cnt / X_imp.shape[0] * 100, 1)
    md_lines.append(f"| {cls} | {cnt} | {pct}% |")

md_lines += [
    "",
    "## 2. Model Comparison (5-fold CV)",
    "",
    "| Model | AUC-ROC | Weighted F1 | Accuracy |",
    "| --- | --- | --- | --- |",
]
for name, m in overall_metrics["all_models"].items():
    star = " ★" if name == best_name else ""
    md_lines.append(f"| {name}{star} | {m['auc']:.4f} | {m['f1']:.4f} | {m['accuracy']:.4f} |")

md_lines += [
    "",
    f"![Model Comparison](model_comparison.png)",
    "",
    "## 3. Best Model – Overall Metrics",
    "",
    f"| Metric | Value |",
    "| --- | --- |",
    f"| Accuracy | {overall_metrics['accuracy']:.4f} |",
    f"| Weighted F1-Score | {overall_metrics['weighted_f1']:.4f} |",
    f"| Weighted AUC-ROC | {overall_metrics['weighted_auc']:.4f} |",
    "",
    "## 4. Per-Class Evaluation",
    "",
    "| Class | Sensitivity | Specificity | Precision | F1-Score | Support |",
    "| --- | --- | --- | --- | --- | --- |",
]
for cls, pc in per_class.items():
    md_lines.append(
        f"| {cls} | {pc['sensitivity']:.4f} | {pc['specificity']:.4f} | "
        f"{pc['precision']:.4f} | {pc['f1']:.4f} | {pc['support']} |"
    )

md_lines += [
    "",
    f"![Per-Class Metrics](per_class_metrics.png)",
    "",
    "## 5. ROC Curves",
    "",
    f"![ROC Curves](roc_curves.png)",
    "",
    "## 6. Precision-Recall Curves",
    "",
    f"![Precision-Recall](precision_recall_curves.png)",
    "",
    "## 7. Confusion Matrix",
    "",
    "```",
    report_str,
    "```",
    "",
    f"![Confusion Matrix](confusion_matrix.png)",
    "",
    "## 8. Explainability – SHAP Analysis",
    "",
    f"![SHAP Feature Importance](shap_summary_bar.png)",
    "",
    f"![SHAP Beeswarm – High Risk](shap_beeswarm_high.png)",
    "",
    "### Top Features by Mean |SHAP| (all classes)",
    "",
    "| Feature | High | Low | Mid | Mean |SHAP| |",
    "| --- | --- | --- | --- | --- |",
]
for feat, row in shap_df.iterrows():
    md_lines.append(
        f"| {feat} | {row.get('High',0):.5f} | {row.get('Low',0):.5f} | "
        f"{row.get('Mid',0):.5f} | {row['Mean |SHAP| (all classes)']:.5f} |"
    )

md_lines += [
    "",
    "## 9. Feature Distributions",
    "",
    f"![Feature Distributions](feature_distributions.png)",
    "",
    "---",
    "*This report was auto-generated by the CDSS training pipeline.*",
]

with open(os.path.join(RESULTS_DIR, "evaluation_report.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines))
print("Saved: evaluation_report.md")

# ─────────────────────────────────────────────────────────────────────────────
#  MODELS FOLDER  – artefacts loaded by the FastAPI backend
# ─────────────────────────────────────────────────────────────────────────────
joblib.dump(best_clf,  os.path.join(MODELS_DIR, "model.joblib"))
joblib.dump(le,        os.path.join(MODELS_DIR, "label_encoder.joblib"))
joblib.dump(imputer,   os.path.join(MODELS_DIR, "imputer.joblib"))
joblib.dump(explainer, os.path.join(MODELS_DIR, "shap_explainer.joblib"))

with open(os.path.join(MODELS_DIR, "features.json"), "w") as f:
    json.dump(FEATURES, f)

# API also reads metrics from the models folder
with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
    json.dump(overall_metrics, f, indent=2)

print(f"\nAll artefacts  -> {MODELS_DIR}")
print(f"All results    -> {RESULTS_DIR}")
print("Training complete.")
