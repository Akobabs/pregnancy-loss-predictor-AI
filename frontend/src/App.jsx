import { useState } from "react";
import PatientForm from "./components/PatientForm";
import RiskDashboard from "./components/RiskDashboard";
import ShapChart from "./components/ShapChart";
import ModelMetrics from "./components/ModelMetrics";
import { predict } from "./api/client";
import "./App.css";

export default function App() {
  const [result, setResult]   = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  async function handleSubmit(patientData) {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await predict(patientData);
      setResult(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-inner">
          <div className="header-logo">
            <span className="logo-icon">🩺</span>
            <div>
              <h1>Pregnancy Risk Predictor</h1>
              <p>Clinical Decision Support System — AI-powered maternal risk stratification</p>
            </div>
          </div>
          <div className="header-badge">Powered by XAI + SHAP</div>
        </div>
      </header>

      <main className="app-main">
        <div className="left-panel">
          <PatientForm onSubmit={handleSubmit} loading={loading} />
          <ModelMetrics />
        </div>

        <div className="right-panel">
          {loading && (
            <div className="loading-card">
              <div className="spinner" />
              <p>Running clinical risk analysis…</p>
            </div>
          )}

          {error && (
            <div className="error-card">
              <strong>Analysis failed:</strong> {error}
            </div>
          )}

          {result && !loading && (
            <>
              <RiskDashboard result={result} />
              <ShapChart shapValues={result.shap_values} riskLevel={result.risk_level} />
              <div className="disclaimer">
                <strong>Clinical Disclaimer:</strong> This tool is intended to assist—not replace—
                clinical judgement. All outputs must be reviewed by a qualified healthcare professional
                before any clinical decision is made.
              </div>
            </>
          )}

          {!result && !loading && !error && (
            <div className="placeholder-card">
              <span className="placeholder-icon">📋</span>
              <p>
                Enter patient parameters on the left and click <strong>Assess Risk</strong> to
                generate a clinical risk report with explainability analysis.
              </p>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
