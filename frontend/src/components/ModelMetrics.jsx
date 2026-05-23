import { useEffect, useState } from "react";
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis,
  PolarRadiusAxis, ResponsiveContainer, Tooltip,
} from "recharts";
import { getMetrics } from "../api/client";

const CLASS_COLORS = { High: "#e74c3c", Mid: "#f39c12", Low: "#27ae60" };

export default function ModelMetrics() {
  const [metrics, setMetrics] = useState(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (open && !metrics) {
      getMetrics().then(setMetrics).catch(console.error);
    }
  }, [open, metrics]);

  return (
    <div className="metrics-section">
      <button className="metrics-toggle" onClick={() => setOpen((v) => !v)}>
        {open ? "▲ Hide" : "▼ Show"} Model Performance Metrics
      </button>

      {open && (
        <div className="metrics-body">
          {!metrics ? (
            <p className="loading-text">Loading metrics…</p>
          ) : (
            <>
              <div className="metrics-header">
                <span className="metrics-model">{metrics.model}</span>
                <div className="metrics-pills">
                  <Pill label="Accuracy" value={`${(metrics.accuracy * 100).toFixed(1)}%`} />
                  <Pill label="Weighted F1" value={metrics.weighted_f1.toFixed(3)} />
                  <Pill label="Weighted AUC" value={metrics.weighted_auc.toFixed(3)} />
                </div>
              </div>

              {/* Per-class table */}
              <div className="per-class-table">
                <table>
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Sensitivity</th>
                      <th>Specificity</th>
                      <th>Precision</th>
                      <th>F1</th>
                      <th>Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.classes.map((cls) => {
                      const pc = metrics.per_class[cls];
                      return (
                        <tr key={cls}>
                          <td style={{ color: CLASS_COLORS[cls], fontWeight: 600 }}>{cls}</td>
                          <td>{(pc.sensitivity * 100).toFixed(1)}%</td>
                          <td>{(pc.specificity * 100).toFixed(1)}%</td>
                          <td>{(pc.precision * 100).toFixed(1)}%</td>
                          <td>{(pc.f1 * 100).toFixed(1)}%</td>
                          <td>{pc.support}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Radar chart – per-class F1 */}
              <div className="radar-wrap">
                <p className="chart-title">F1 by Class</p>
                <ResponsiveContainer width="100%" height={220}>
                  <RadarChart
                    data={metrics.classes.map((cls) => ({
                      class: cls,
                      F1: +(metrics.per_class[cls].f1 * 100).toFixed(1),
                    }))}
                  >
                    <PolarGrid />
                    <PolarAngleAxis dataKey="class" />
                    <PolarRadiusAxis angle={30} domain={[0, 100]} />
                    <Radar dataKey="F1" stroke="#5c67f2" fill="#5c67f2" fillOpacity={0.25} />
                    <Tooltip formatter={(v) => `${v}%`} />
                  </RadarChart>
                </ResponsiveContainer>
              </div>

              {/* All models comparison */}
              <div className="model-comparison">
                <p className="chart-title">Model Comparison (5-fold CV)</p>
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>AUC</th>
                      <th>F1</th>
                      <th>Accuracy</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(metrics.all_models).map(([name, m]) => (
                      <tr key={name} className={name === metrics.model ? "best-row" : ""}>
                        <td>{name} {name === metrics.model ? "★" : ""}</td>
                        <td>{m.auc?.toFixed(4)}</td>
                        <td>{m.f1?.toFixed(4)}</td>
                        <td>{m.accuracy?.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

function Pill({ label, value }) {
  return (
    <div className="metric-pill">
      <span className="pill-label">{label}</span>
      <span className="pill-value">{value}</span>
    </div>
  );
}
