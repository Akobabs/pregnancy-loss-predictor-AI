import { useState } from "react";

const DEFAULTS = {
  age: 28,
  systolic_bp: 110,
  diastolic_bp: 70,
  blood_sugar: 7.5,
  body_temp: 98.0,
  bmi: 22.0,
  prev_complications: 0,
  preexisting_diabetes: 0,
  gestational_diabetes: 0,
  mental_health: 0,
  heart_rate: 75,
};

const FIELDS = [
  {
    key: "age", label: "Age", unit: "years", type: "number", min: 10, max: 60, step: 1,
    info: {
      definition: "Patient's age at time of assessment.",
      range: "Reproductive age: 15–49 years.",
      clinical: "Age <18 or ≥35 (advanced maternal age) significantly increases obstetric risk.",
    },
  },
  {
    key: "systolic_bp", label: "Systolic BP", unit: "mmHg", type: "number", min: 60, max: 200, step: 1,
    info: {
      definition: "The pressure in arteries when the heart beats (upper number).",
      range: "Normal: 90–120 mmHg. Elevated: 120–129. High: ≥130.",
      clinical: "Systolic BP ≥140 mmHg during pregnancy may indicate pre-eclampsia.",
    },
  },
  {
    key: "diastolic_bp", label: "Diastolic BP", unit: "mmHg", type: "number", min: 40, max: 130, step: 1,
    info: {
      definition: "Arterial pressure between heartbeats (lower number).",
      range: "Normal: 60–80 mmHg. High: ≥90 mmHg.",
      clinical: "Diastolic BP ≥90 mmHg is a key diagnostic threshold for gestational hypertension.",
    },
  },
  {
    key: "blood_sugar", label: "Blood Sugar", unit: "mmol/L", type: "number", min: 3, max: 30, step: 0.1,
    info: {
      definition: "Fasting blood glucose concentration.",
      range: "Normal fasting: 3.9–5.5 mmol/L. Pre-diabetic: 5.6–6.9. Diabetic: ≥7.0.",
      clinical: "Elevated glucose in pregnancy is linked to gestational diabetes and foetal macrosomia.",
    },
  },
  {
    key: "body_temp", label: "Body Temperature", unit: "°F", type: "number", min: 95, max: 105, step: 0.1,
    info: {
      definition: "Core body temperature measured orally or axillary.",
      range: "Normal: 97.8–99.1 °F (36.6–37.3 °C). Fever: ≥100.4 °F (38 °C).",
      clinical: "Maternal fever during pregnancy can indicate infection and is associated with foetal distress.",
    },
  },
  {
    key: "bmi", label: "BMI", unit: "kg/m²", type: "number", min: 10, max: 60, step: 0.1,
    info: {
      definition: "Body Mass Index — weight (kg) divided by height² (m²).",
      range: "Underweight: <18.5. Normal: 18.5–24.9. Overweight: 25–29.9. Obese: ≥30.",
      clinical: "BMI ≥30 increases risk of gestational diabetes, hypertension, and caesarean delivery.",
    },
  },
  {
    key: "heart_rate", label: "Heart Rate", unit: "bpm", type: "number", min: 40, max: 200, step: 1,
    info: {
      definition: "Resting heart rate — number of heartbeats per minute.",
      range: "Normal resting: 60–100 bpm. During pregnancy: up to 100 bpm is typical.",
      clinical: "Persistent tachycardia (>100 bpm) may signal anaemia, infection, or cardiac compromise.",
    },
  },
  {
    key: "prev_complications", label: "Previous Complications", type: "toggle",
    info: {
      definition: "History of prior obstetric complications (e.g. miscarriage, preterm birth, stillbirth, haemorrhage).",
      range: "Binary: Yes (1) / No (0).",
      clinical: "A history of obstetric complications is one of the strongest independent predictors of recurrence.",
    },
  },
  {
    key: "preexisting_diabetes", label: "Pre-existing Diabetes", type: "toggle",
    info: {
      definition: "Diagnosed Type 1 or Type 2 diabetes mellitus present before pregnancy.",
      range: "Binary: Yes (1) / No (0).",
      clinical: "Pre-existing diabetes triples the risk of congenital anomalies and increases stillbirth risk.",
    },
  },
  {
    key: "gestational_diabetes", label: "Gestational Diabetes", type: "toggle",
    info: {
      definition: "Glucose intolerance first identified during the current pregnancy.",
      range: "Binary: Yes (1) / No (0).",
      clinical: "Affects 2–10% of pregnancies; increases risk of macrosomia, pre-eclampsia, and neonatal hypoglycaemia.",
    },
  },
  {
    key: "mental_health", label: "Mental Health Concern", type: "toggle",
    info: {
      definition: "Clinician-identified mental health issue (depression, anxiety, PTSD, etc.).",
      range: "Binary: Yes (1) / No (0).",
      clinical: "Perinatal mental health disorders affect 10–20% of pregnant women and are linked to adverse birth outcomes.",
    },
  },
];

function InfoTooltip({ info }) {
  return (
    <span className="info-wrap">
      <span className="info-icon" tabIndex={0} aria-label="More information">ⓘ</span>
      <span className="info-popup" role="tooltip">
        <span className="info-def">{info.definition}</span>
        <span className="info-row"><strong>Range:</strong> {info.range}</span>
        {info.clinical && (
          <span className="info-row info-clinical">
            <strong>Clinical note:</strong> {info.clinical}
          </span>
        )}
      </span>
    </span>
  );
}

export default function PatientForm({ onSubmit, loading }) {
  const [form, setForm] = useState(DEFAULTS);

  function handleChange(key, value) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  function handleSubmit(e) {
    e.preventDefault();
    const payload = { ...form };
    FIELDS.forEach(({ key, type }) => {
      if (type === "number") payload[key] = parseFloat(form[key]);
      if (type === "toggle") payload[key] = parseInt(form[key]);
    });
    onSubmit(payload);
  }

  const numeric = FIELDS.filter((f) => f.type === "number");
  const toggles = FIELDS.filter((f) => f.type === "toggle");

  return (
    <form onSubmit={handleSubmit} className="patient-form">
      <h2 className="form-title">Patient Clinical Parameters</h2>

      <div className="fields-grid">
        {numeric.map(({ key, label, unit, min, max, step, info }) => (
          <div className="field-group" key={key}>
            <label htmlFor={key}>
              <span className="label-text">
                {label}
                {unit && <span className="unit"> ({unit})</span>}
              </span>
              <InfoTooltip info={info} />
            </label>
            <input
              id={key}
              type="number"
              min={min}
              max={max}
              step={step}
              value={form[key]}
              onChange={(e) => handleChange(key, e.target.value)}
              required
            />
          </div>
        ))}
      </div>

      <div className="toggles-section">
        <p className="toggles-heading">Clinical History &amp; Conditions</p>
        {toggles.map(({ key, label, info }) => (
          <div key={key} className="toggle-row">
            <span className="toggle-text">
              {label}
              <InfoTooltip info={info} />
            </span>
            <button
              type="button"
              role="switch"
              aria-checked={form[key] === 1}
              aria-label={label}
              className={`toggle-btn ${form[key] === 1 ? "on" : "off"}`}
              onClick={() => handleChange(key, form[key] === 1 ? 0 : 1)}
            >
              <span className="toggle-thumb" />
            </button>
          </div>
        ))}
      </div>

      <button type="submit" className="submit-btn" disabled={loading}>
        {loading ? "Analysing…" : "Assess Risk"}
      </button>
    </form>
  );
}
