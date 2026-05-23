import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ReferenceLine, ResponsiveContainer, Cell,
} from "recharts";

const POSITIVE_COLOR = "#e74c3c";
const NEGATIVE_COLOR = "#27ae60";
const Y_AXIS_WIDTH   = 170;   // wide enough for "Pre-existing Diabetes"
const BAR_HEIGHT     = 38;    // px per bar
const CHART_PADDING  = 50;    // top + bottom padding

function CustomTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const { display_name, shap_value, value } = payload[0].payload;
  const positive = shap_value >= 0;
  return (
    <div className="shap-tooltip">
      <p className="shap-tooltip-name">{display_name}</p>
      <p>Patient value: <strong>{value}</strong></p>
      <p>
        SHAP contribution:{" "}
        <strong style={{ color: positive ? POSITIVE_COLOR : NEGATIVE_COLOR }}>
          {positive ? "+" : ""}{shap_value.toFixed(4)}
        </strong>
      </p>
      <p className="shap-tooltip-dir">
        This feature <em>{positive ? "increases" : "decreases"}</em> the predicted risk.
      </p>
    </div>
  );
}

export default function ShapChart({ shapValues, riskLevel }) {
  if (!shapValues?.length) return null;

  // Sort ascending so most-negative bar is at top, most-positive at bottom
  const data = [...shapValues].sort((a, b) => a.shap_value - b.shap_value);
  const chartHeight = data.length * BAR_HEIGHT + CHART_PADDING;

  return (
    <div className="shap-section">
      <h3 className="shap-title">Why this prediction? — SHAP Feature Contributions</h3>
      <p className="shap-subtitle">
        All {data.length} features ranked by their contribution to the{" "}
        <strong>{riskLevel}</strong> classification. Hover a bar for details.
      </p>

      <ResponsiveContainer width="100%" height={chartHeight}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 8, right: 48, bottom: 8, left: 8 }}
        >
          <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e7eb" />
          <XAxis
            type="number"
            tickFormatter={(v) => v.toFixed(3)}
            tick={{ fontSize: 11, fill: "#6b7280" }}
            tickLine={false}
            axisLine={{ stroke: "#e5e7eb" }}
          />
          <YAxis
            type="category"
            dataKey="display_name"
            width={Y_AXIS_WIDTH}
            tick={{ fontSize: 12, fill: "#374151" }}
            tickLine={false}
            axisLine={false}
          />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: "rgba(92,103,242,0.06)" }} />
          <ReferenceLine x={0} stroke="#9ca3af" strokeWidth={1.5} />
          <Bar dataKey="shap_value" radius={[0, 4, 4, 0]} isAnimationActive={true}>
            {data.map((entry, i) => (
              <Cell
                key={i}
                fill={entry.shap_value >= 0 ? POSITIVE_COLOR : NEGATIVE_COLOR}
                fillOpacity={0.82}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      <div className="shap-legend">
        <span className="legend-dot" style={{ background: POSITIVE_COLOR }} />
        Increases predicted risk
        <span className="legend-dot" style={{ background: NEGATIVE_COLOR, marginLeft: 16 }} />
        Decreases predicted risk
      </div>
    </div>
  );
}
