const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export async function predict(patientData) {
  const res = await fetch(`${BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patientData),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Prediction failed");
  }
  return res.json();
}

export async function getMetrics() {
  const res = await fetch(`${BASE}/metrics`);
  if (!res.ok) throw new Error("Failed to load metrics");
  return res.json();
}
