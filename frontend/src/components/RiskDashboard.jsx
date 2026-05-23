import { PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer } from "recharts";

const RISK_CONFIG = {
  High: { color: "#e74c3c", bg: "#fdecea", label: "HIGH RISK",   icon: "⚠" },
  Mid:  { color: "#f39c12", bg: "#fef9e7", label: "MEDIUM RISK", icon: "⚡" },
  Low:  { color: "#27ae60", bg: "#eafaf1", label: "LOW RISK",    icon: "✓" },
};

const DEFAULT_COLOR = "#95a5a6";

function ConfidenceGauge({ value, color }) {
  const pct = Math.round(value * 100);
  const r = 45;
  const circumference = 2 * Math.PI * r;
  const dash = (pct / 100) * circumference;

  return (
    <div className="gauge-wrap">
      <svg width="120" height="120" viewBox="0 0 110 110">
        <circle cx="55" cy="55" r={r} fill="none" stroke="#e9ecef" strokeWidth="10" />
        <circle
          cx="55" cy="55" r={r}
          fill="none"
          stroke={color}
          strokeWidth="10"
          strokeDasharray={`${dash} ${circumference}`}
          strokeLinecap="round"
          transform="rotate(-90 55 55)"
        />
        <text x="55" y="52" textAnchor="middle" fontSize="17" fontWeight="700" fill={color}>
          {pct}%
        </text>
        <text x="55" y="68" textAnchor="middle" fontSize="9" fill="#9ca3af">
          confidence
        </text>
      </svg>
    </div>
  );
}

function ProbabilityBars({ probabilities }) {
  return (
    <div className="prob-table">
      <p className="chart-title">Class Probabilities</p>
      {Object.entries(probabilities)
        .sort(([, a], [, b]) => b - a)
        .map(([cls, prob]) => {
          const color = RISK_CONFIG[cls]?.color ?? DEFAULT_COLOR;
          return (
            <div key={cls} className="prob-row">
              <span className="prob-cls" style={{ color }}>{cls}</span>
              <div className="prob-bar-wrap">
                <div
                  className="prob-bar"
                  style={{ width: `${Math.max(prob * 100, 0.5)}%`, background: color }}
                />
              </div>
              <span className="prob-val">{(prob * 100).toFixed(1)}%</span>
            </div>
          );
        })}
    </div>
  );
}

const PieTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null;
  const { name, value } = payload[0];
  return (
    <div className="shap-tooltip">
      <strong>{name} Risk</strong>
      <p>{(value * 100).toFixed(2)}% probability</p>
    </div>
  );
};

export default function RiskDashboard({ result }) {
  const { risk_level, probabilities, confidence } = result;
  const cfg = RISK_CONFIG[risk_level] ?? RISK_CONFIG.Low;

  const pieData = Object.entries(probabilities).map(([name, value]) => ({ name, value }));

  return (
    <div className="risk-dashboard" style={{ borderColor: cfg.color }}>

      {/* ── Risk badge ── */}
      <div className="risk-badge" style={{ background: cfg.bg, color: cfg.color }}>
        <span className="risk-icon">{cfg.icon}</span>
        <div>
          <div className="risk-label">{cfg.label}</div>
          <div className="risk-sub">Predicted Risk Classification</div>
        </div>
      </div>

      {/* ── Top row: gauge + bars ── */}
      <div className="dashboard-top">
        <ConfidenceGauge value={confidence} color={cfg.color} />
        <ProbabilityBars probabilities={probabilities} />
      </div>

      {/* ── Donut chart ── */}
      <div className="donut-wrap">
        <p className="chart-title">Probability Breakdown</p>
        <ResponsiveContainer width="100%" height={200}>
          <PieChart>
            <Pie
              data={pieData}
              cx="50%"
              cy="50%"
              innerRadius={55}
              outerRadius={80}
              paddingAngle={pieData.length > 1 ? 3 : 0}
              dataKey="value"
              isAnimationActive={true}
            >
              {pieData.map(({ name }) => (
                <Cell
                  key={name}
                  fill={RISK_CONFIG[name]?.color ?? DEFAULT_COLOR}
                />
              ))}
            </Pie>
            <Tooltip content={<PieTooltip />} />
            <Legend
              formatter={(value) => (
                <span style={{ fontSize: "0.8rem", color: "#374151" }}>{value} Risk</span>
              )}
            />
          </PieChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
