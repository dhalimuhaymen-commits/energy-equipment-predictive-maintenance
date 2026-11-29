# Energy Equipment Anomaly Detection & Monitoring

A reproducible Python portfolio project that simulates equipment sensor telemetry, detects unusual readings with Isolation Forest, and explores alerts in a Streamlit dashboard.

> **Important:** This project uses *synthetic, invented sensor data*. It does **not** use any manufacturer's proprietary telemetry. It is an anomaly detection **prototype**, not a validated predictor of future breakdowns or a safety-critical monitoring solution.

## Features

- Generates hourly readings for five hypothetical machines (temperature, vibration, pressure, voltage, power)
- Injects labeled simulated fault episodes for objective evaluation
- Fits Isolation Forest on healthy historical readings and compares it with a temperature threshold
- Tunes alert cutoffs on validation data and reports precision, recall, F1, and confusion matrices on later test data
- Displays per-equipment sensor trends and detected anomalies in a Streamlit dashboard
- Tests reproducibility, split boundaries, healthy-only fitting, threshold selection, and metric calculations

## Quick start (macOS / VS Code Terminal)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.generate_data
python -m src.train_model
streamlit run app.py
```

Open the local address shown by Streamlit (usually `http://localhost:8501`). To run tests:

```bash
python -m pytest -q
```

## Project layout

```text
app.py                  # Streamlit dashboard
src/generate_data.py    # Reproducible synthetic telemetry
src/train_model.py     # Chronological split, model, evaluation
requirements.txt
README.md
tests/test_pipeline.py
data/synthetic_equipment.csv  # Generated sample dataset
outputs/metrics.json         # Generated evaluation metrics
outputs/test_predictions.csv # Predictions for dashboard
outputs/model.joblib         # Trained model; never load untrusted pickle files
```

## How the synthetic dataset is generated

`python -m src.generate_data` uses NumPy’s `default_rng(42)` to simulate five assets over 30 days starting January 1, 2026, at midnight, with one reading per hour per asset. The 3,600 rows are sorted by timestamp and then by equipment ID (`EQ-001` through `EQ-005`).

For hour of day `h`, the load is `L = 0.5 + 0.2 × sin(2πh / 24) + N(0, 0.04)`. For asset number `m` (starting at 1) and `T` total hourly timestamps, the fault episodes start at the zero-based indices `floor(0.28 × T) + 2m` and `floor(0.78 × T) + 3m`. Each lasts 22 hours or until the dataset ends, whichever comes first. The binary fault flag `F` is recorded as `anomaly_label`.

| Sensor | Calculation before the fault shift | Fault shift when `F = 1` |
|---|---|---:|
| Temperature (°C) | `63 + 10L + N(0, 1.2)` | +13 |
| Vibration (mm/s) | `2.2 + 0.7L + N(0, 0.16)` | +2.5 |
| Pressure (bar) | `8.3 + 0.5L + N(0, 0.13)` | −1.8 |
| Voltage (V) | `400 + N(0, 2.5)` | −9 |
| Power (kW) | `90 + 25L + N(0, 2)` | +12 |

Each `N(0, σ)` is a separate Gaussian noise draw with mean zero and standard deviation `σ`. Load is shared across four sensors in each row.

## How the benchmark works

1. **Split by time.** The cutoffs are at indices `floor(0.20 × T)` and `floor(0.65 × T)` in the sorted unique timestamps. All assets at a given timestamp go into the same partition. With the default data, validation starts January 7 at midnight and test starts January 20 at noon, with 720, 1,620, and 1,260 rows in training, validation, and test. The first simulated fault wave falls in validation and the second in test. The pipeline rejects a cutoff between consecutive fault readings for the same asset, including across a telemetry gap. It also rejects validation windows without both classes.
2. **Fit the model.** Isolation Forest fits on the five sensor columns from healthy training rows. Its randomly split trees isolate unusual points in fewer steps on average. The pipeline uses `-score_samples(...)` so higher scores indicate more unusual readings. The baseline uses temperature directly, with higher readings indicating possible faults.
3. **Choose each threshold on validation.** For each method, try cutoff values from its validation scores and pick the one with the highest row-level F1. Ties favor the highest cutoff, which yields fewer alerts. Both rules alert when the value is greater than or equal to the selected threshold. For scoring new rows with the saved forest, use the negated raw score and the threshold in `metrics.json`.
4. **Evaluate on test.** Apply the selected cutoffs to the later test rows. Precision is `TP / (TP + FP)`, recall is `TP / (TP + FN)`, and F1 is `2TP / (2TP + FP + FN)`. A zero denominator yields zero for that metric. Each confusion matrix uses actual classes as rows and predicted classes as columns, in order healthy then fault. The dashboard’s alert counts are flagged machine-hours. Its comparison table reports both methods, and the full JSON includes both confusion matrices.

## Limitations

The split fractions are tailored to the simulator’s known fault schedule. The test window uses the same assets, daily load pattern, and fault signature as validation. Every fault produces a large, immediate shift in all five sensors, and the clean training labels are available by construction. The dataset contains no gradual degradation, maintenance outcomes, or real fuel-cell telemetry. Treat the scores as a benchmark for detecting simulated faults on these assets. Event-level detection delay and field performance require a benchmark with more varied fault episodes and operating conditions.

## Next steps

- Add maintenance event logs, gradual degradation, and healthy operating transitions.
- Measure how quickly each method detects an episode and how often it generates a false incident.
- Evaluate on held-out assets and integrate a suitable public condition-monitoring dataset with documented labels and licensing.
