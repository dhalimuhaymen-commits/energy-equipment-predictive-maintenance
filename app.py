"""Interactive dashboard (run: streamlit run app.py)."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Equipment Health Monitor", layout="wide")
st.title("Energy Equipment Health Monitor")
st.warning("DEMO ONLY — simulated sensor measurements and fault labels. Not production monitoring or real-time failure prediction.")

predictions_path = ROOT / "outputs" / "test_predictions.csv"
metrics_path = ROOT / "outputs" / "metrics.json"
if not predictions_path.exists() or not metrics_path.exists():
    st.error("Run: python -m src.generate_data && python -m src.train_model")
    st.stop()

df = pd.read_csv(predictions_path, parse_dates=["timestamp"])
metrics = json.loads(metrics_path.read_text())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Precision", f"{metrics['precision']:.1%}")
c2.metric("Recall", f"{metrics['recall']:.1%}")
c3.metric("False alarms", metrics["false_positives"])
c4.metric("Missed anomalies", metrics["false_negatives"])

equipment = st.selectbox("Equipment", sorted(df["equipment_id"].unique()))
selected = df[df["equipment_id"] == equipment].sort_values("timestamp")

st.subheader("Sensor trends")
metric = st.selectbox("Sensor", ["temperature_c", "vibration_mm_s", "pressure_bar", "voltage_v", "power_kw"])
st.line_chart(selected.set_index("timestamp")[[metric]])

st.subheader("Detected anomalies")
alerts = selected[selected["predicted_anomaly"] == 1]
st.write(f"{len(alerts)} alerts during the evaluation period")
st.dataframe(alerts[["timestamp", metric, "anomaly_score", "anomaly_label"]], use_container_width=True)
st.caption("anomaly_label is the known synthetic fault flag used only for evaluation. Real operational data may not have this label.")

st.subheader("How the model was evaluated")
st.write(metrics["split"])
if "baseline" in metrics:
    st.write("Both alert thresholds were chosen on validation data. The table shows results on the later test window.")
    comparison = pd.DataFrame(
        {
            "Isolation Forest": {key: metrics[key] for key in ("precision", "recall", "f1")},
            "Temperature threshold": {key: metrics["baseline"][key] for key in ("precision", "recall", "f1")},
        }
    ).T
    st.table(comparison.style.format("{:.2%}"))
st.json(metrics)
