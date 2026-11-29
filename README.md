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

## Phase 2A fuel-cell-inspired degradation simulator

This is an illustrative simulation with invented coefficients. Phase 1 continues to use its original CSV.

Run the new generator with:

```bash
python -m src.generate_degradation_data --days 60 --assets 6 --seed 42
```

The module writes two separate files under `data/` by default. Use `--output-dir` to choose another directory or `--missing-rate` to change the default 1% probability per sensor reading.

| File | Columns |
|---|---|
| `synthetic_degradation_telemetry.csv` | `timestamp`, `asset_id`, `load_fraction`, `current_a`, `voltage_v`, `power_kw`, `temperature_c`, `fuel_flow_slpm`, `air_flow_slpm` |
| `synthetic_degradation_events.csv` | `timestamp`, `asset_id`, `event_type` (degradation onset or maintenance), `severity` (mild, moderate, or severe) |

Timestamps are hourly from January 1, 2026 at midnight, with no assigned timezone. Both files are sorted by timestamp and asset ID. Flow is expressed in standard liters per minute. The telemetry has one row per asset-hour. The event log provides two ground-truth events per asset for joining by asset ID and timestamp.

### Simulator equations

1. **Load.** At hour `t`, load is `L(t) = clip(b + a sin(2πt/24 + φ) + step + noise, 0.25, 1.0)`. Each asset draws a baseline `b` from 0.50–0.72, amplitude `a` from 0.08–0.20, and phase `φ` from 0–2π. Each day it draws a load step from −0.10, 0, or +0.10. Hourly load noise has standard deviation 0.02.
2. **Degradation.** For a run of `T` hours, onset `o` is drawn at 20–45% of the run and maintenance `m` at 65–85%, rounded down to whole hours. Severity cycles through mild, moderate, and severe by asset. Each asset draws a target voltage loss `P` of 0.4–1.0 V, 3–6 V, or 8–14 V, respectively. Loss is zero through the onset hour, then rises by `r = P/(m − o)` volts per hour. At maintenance, a random 45–85% of the target loss is removed. From then on the remaining loss grows at `0.35r`, capped at `P`. Mild losses are smaller than the voltage sensor's noise standard deviation, so healthy and mildly degraded readings can overlap even at similar loads.
3. **Ideal sensor signals.** Current is `I = I_max × L`, with `I_max` drawn from 210–260 A per asset. Voltage is `V = V_base − 28L − loss`, with `V_base` drawn from 408–418 V per asset. Power is `V × I / 1000` kW. At the same load, gradual voltage loss therefore lowers power. Temperature is `670 + 85L` °C, fuel flow is `12 + 36L`, and air flow is `100 + 220L`.
4. **Measurement effects.** In CSV sensor order (current, voltage, power, temperature, fuel flow, air flow), independent zero-mean Gaussian noise has standard deviations `[0.8, 1.1, 0.45, 1.8, 0.35, 1.5]`. Each sensor drifts linearly from zero bias to an asset-specific endpoint drawn uniformly within ±`[1.8, 1.4, 0.7, 3, 0.8, 3]` in the same units. Sensor readings are independently blanked with the configured probability. Timestamps, asset IDs, and load are always recorded. The same seed and settings reproduce both tables.

### Limitations

The equations use simplified load relationships and one voltage-loss mechanism. They omit electrochemistry, thermal inertia, efficiency changes, startup and shutdown behavior, and real maintenance procedures. Independent sensor errors can make measured power differ from measured voltage times measured current. Independent missing values approximate sporadic gaps, while real telemetry can also have prolonged or correlated outages. The event log reflects the simulator's exact schedule. Field onset times and maintenance effects are often uncertain.


## Next steps
- Train and evaluate anomaly detection methods on the degradation dataset.
- Add load-adjusted rolling features using only current and past measurements.
- Compare Isolation Forest with sensor thresholds and trend-based detection.
- Measure event-level detection, false alerts, and detection delay.
- Evaluate generalization to held-out assets.
- Benchmark suitable publicly available experimental fuel-cell data separately.

