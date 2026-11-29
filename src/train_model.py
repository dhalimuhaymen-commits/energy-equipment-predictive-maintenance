"""Fit on historical data, tune alert thresholds on validation, and report test results."""
from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_recall_curve

from .generate_data import SENSORS

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SENSOR = "temperature_c"


def split_data(df):
    """Use fixed timestamp cutoffs and reject any split that divides a fault."""
    times = df["timestamp"].sort_values().unique()
    if len(times) < 5:
        raise ValueError("At least five distinct timestamps are required")
    validation_start = times[len(times) * 20 // 100]
    test_start = times[len(times) * 65 // 100]

    # Treat consecutive fault readings per asset as one episode. A telemetry
    # gap alone gives no evidence that an asset recovered.
    ordered = df.sort_values("timestamp")
    previous = ordered.groupby("equipment_id")[["timestamp", "anomaly_label"]].shift()
    consecutive_faults = ordered["anomaly_label"].eq(1) & previous["anomaly_label"].eq(1)
    for cutoff in (validation_start, test_start):
        crosses = (
            consecutive_faults
            & previous["timestamp"].lt(cutoff)
            & ordered["timestamp"].ge(cutoff)
        )
        if crosses.any():
            raise ValueError(f"Timestamp cutoff {cutoff} would split a fault episode")

    train = df.loc[df["timestamp"] < validation_start]
    validation = df.loc[df["timestamp"].ge(validation_start) & df["timestamp"].lt(test_start)]
    test = df.loc[df["timestamp"] >= test_start]
    return train, validation, test


def select_threshold(actual, scores):
    """Maximize validation F1, preferring the highest threshold on ties."""
    if set(actual) != {0, 1}:
        raise ValueError("Validation needs both healthy and fault readings")
    precision, recall, thresholds = precision_recall_curve(actual, scores)

    # The last precision/recall pair has no threshold and cannot be selected.
    best_f1 = -1.0
    best_threshold = None
    for p, r, threshold in zip(precision[:-1], recall[:-1], thresholds):
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if f1 >= best_f1:  # sklearn returns thresholds in increasing order.
            best_f1 = f1
            best_threshold = threshold
    return float(best_threshold)


def evaluate(actual, predicted):
    """Summarize row-level metrics with fault as the positive class."""
    tn, fp, fn, tp = map(int, confusion_matrix(actual, predicted, labels=[0, 1]).ravel())
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def run_training(csv_path=None, output_dir=None):
    csv_path = Path(csv_path) if csv_path else ROOT / "data" / "synthetic_equipment.csv"
    output_dir = Path(output_dir) if output_dir else ROOT / "outputs"
    df = pd.read_csv(csv_path)
    required = {"timestamp", "equipment_id", "anomaly_label", *SENSORS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if df[["timestamp", "equipment_id"]].isna().any().any():
        raise ValueError("Every reading needs a timestamp and equipment ID")
    if df.duplicated(["equipment_id", "timestamp"]).any():
        raise ValueError("Expected one reading per equipment and timestamp")
    if not df["anomaly_label"].isin([0, 1]).all():
        raise ValueError("Fault labels must be 0 or 1")
    if df[SENSORS].isna().any().any():
        raise ValueError("Sensor columns contain missing values")

    train, validation, test = split_data(df)
    healthy = train.loc[train["anomaly_label"].eq(0), SENSORS]
    if healthy.empty:
        raise ValueError("Training needs healthy historical readings")

    model = IsolationForest(n_estimators=150, contamination="auto", random_state=42)
    model.fit(healthy)
    # score_samples returns lower values for more unusual readings.
    # Flip its sign and tune the cutoff separately from sklearn's predict().
    validation_labels = validation["anomaly_label"]
    forest_threshold = select_threshold(validation_labels, -model.score_samples(validation[SENSORS]))
    sensor_threshold = select_threshold(validation_labels, validation[BASELINE_SENSOR])

    test = test.copy()
    test["anomaly_score"] = -model.score_samples(test[SENSORS])
    test["predicted_anomaly"] = test["anomaly_score"].ge(forest_threshold).astype(int)
    test["baseline_predicted_anomaly"] = test[BASELINE_SENSOR].ge(sensor_threshold).astype(int)
    actual = test["anomaly_label"]
    forest_metrics = evaluate(actual, test["predicted_anomaly"])
    baseline_metrics = evaluate(actual, test["baseline_predicted_anomaly"])

    metrics = {
        "data_source": "Synthetic equipment telemetry",
        "model": "IsolationForest",
        "split": "Chronological 20% training / 45% validation / 35% test",
        "train_rows": len(healthy),
        "train_window_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "train_end_exclusive": str(validation["timestamp"].min()),
        "test_start_inclusive": str(test["timestamp"].min()),
        "threshold_selection": "Maximum validation F1; ties favor the highest threshold",
        "isolation_forest_threshold": forest_threshold,
        **forest_metrics,  # Keep the dashboard's existing metric keys.
        "baseline": {
            "sensor": BASELINE_SENSOR,
            "threshold": sensor_threshold,
            **baseline_metrics,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    test.to_csv(output_dir / "test_predictions.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_training(), indent=2))
