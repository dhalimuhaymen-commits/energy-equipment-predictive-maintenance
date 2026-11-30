"""Benchmark three causal detectors on independent Phase 2A simulation runs."""

from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import precision_recall_curve

from .generate_degradation_data import make_degradation_dataset
from .train_model import evaluate

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {"training": 42, "validation": 43, "test": 44}
METHODS = ("isolation_forest", "voltage_threshold", "voltage_trend")
INPUT_COLUMNS = ["timestamp", "asset_id", "load_fraction", "voltage_v", "power_kw"]
HOUR = timedelta(hours=1)


def prepare_run(telemetry, events, cohort):
    """Align one onset and maintenance pair with each complete hourly asset history."""
    readings = telemetry[INPUT_COLUMNS].sort_values(["asset_id", "timestamp"]).reset_index(drop=True)
    if readings[["timestamp", "asset_id"]].isna().any().any():
        raise ValueError("Telemetry needs valid timestamps and asset IDs")
    intervals = events.pivot(index="asset_id", columns="event_type", values="timestamp")
    if set(intervals.columns) != {"degradation_onset", "maintenance"}:
        raise ValueError("Each asset needs one onset and one maintenance event")
    if set(intervals.index) != set(readings["asset_id"]) or intervals.isna().any().any():
        raise ValueError("Telemetry and complete event pairs must cover the same assets")

    bounds = readings.groupby("asset_id")["timestamp"].agg(["min", "max"])
    spacing = readings.groupby("asset_id")["timestamp"].diff().dropna()
    if not spacing.eq(HOUR).all():
        raise ValueError("Expected one row per consecutive asset-hour")
    onset = intervals["degradation_onset"]
    maintenance = intervals["maintenance"]
    if not (onset.gt(bounds["min"]) & onset.lt(maintenance) & maintenance.le(bounds["max"])).all():
        raise ValueError("Every run must contain healthy history and the whole degradation episode")
    reading_keys = pd.MultiIndex.from_frame(readings[["asset_id", "timestamp"]])
    for event_type in intervals:
        event_keys = pd.MultiIndex.from_arrays([intervals.index, intervals[event_type]])
        if not event_keys.isin(reading_keys).all():
            raise ValueError("Events must align with telemetry timestamps")

    readings["asset_id"] = cohort + "/" + readings["asset_id"]
    intervals.index = cohort + "/" + intervals.index
    return readings, intervals


class DegradationDetector:
    """Fit a pooled healthy baseline, then compute three sensor-only scores."""

    def fit(self, healthy):
        self.voltage = LinearRegression()
        self.power = LinearRegression()
        self.forest = IsolationForest(n_estimators=150, random_state=42)
        rows = healthy.dropna(subset=["load_fraction", "voltage_v", "power_kw"])
        if rows.empty:
            raise ValueError("Healthy training needs complete load, voltage and power readings")
        self.voltage.fit(rows[["load_fraction"]], rows["voltage_v"])
        self.power.fit(self.power_design(rows), rows["power_kw"])
        self.forest.fit(self.residuals(rows))
        return self

    @staticmethod
    def power_design(rows):
        load = rows["load_fraction"]
        return pd.DataFrame({"load_fraction": load, "load_squared": load**2})

    def residuals(self, readings):
        """Positive residuals mean the measured sensor is below its load baseline."""
        load_available = readings.loc[readings["load_fraction"].notna()]
        residuals = pd.DataFrame(index=readings.index)
        residuals["voltage_deficit"] = (
            self.voltage.predict(load_available[["load_fraction"]]) - load_available["voltage_v"]
            if not load_available.empty else np.nan
        )
        residuals["power_deficit"] = (
            self.power.predict(self.power_design(load_available)) - load_available["power_kw"]
            if not load_available.empty else np.nan
        )
        return residuals

    def score(self, telemetry):
        readings = telemetry[INPUT_COLUMNS].sort_values(["asset_id", "timestamp"])
        residuals = self.residuals(readings)
        complete = residuals.dropna()
        scores = pd.DataFrame(index=readings.index)
        scores["isolation_forest"] = np.nan
        if not complete.empty:
            scores.loc[complete.index, "isolation_forest"] = -self.forest.score_samples(complete)
        scores["voltage_threshold"] = residuals["voltage_deficit"]

        # Runs have one row per hour. Shift the older window so the windows
        # are disjoint and both end at or before the timestamp being scored.
        deficits = scores["voltage_threshold"].groupby(readings["asset_id"])
        recent = deficits.transform(lambda values: values.rolling(24, min_periods=18).mean())
        older = deficits.transform(lambda values: values.shift(24).rolling(72, min_periods=54).mean())
        scores["voltage_trend"] = (recent - older).where(scores["voltage_threshold"].notna())
        return scores.reindex(telemetry.index)


def choose_threshold(actual, scores):
    """Maximize validation reading F1, treating an unavailable score as no alert."""
    available = scores.notna()
    positives = actual.sum()
    if positives == 0 or actual.all() or not actual[available].any():
        raise ValueError("Threshold selection needs healthy and degraded validation data and scores")
    precision, recall, thresholds = precision_recall_curve(actual[available], scores[available])
    # sklearn recall uses only scored positives. Use all positives instead.
    recall = recall[:-1] * actual[available].sum() / positives
    precision = precision[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluation_readings(readings, intervals):
    onset = readings["asset_id"].map(intervals["degradation_onset"])
    maintenance = readings["asset_id"].map(intervals["maintenance"])
    eligible = readings.loc[readings["timestamp"].lt(maintenance), ["asset_id", "timestamp"]].copy()
    eligible["degraded"] = eligible["timestamp"].ge(onset)
    return eligible


def event_metrics(readings, alerted, intervals):
    """Credit the first alert episode starting inside each asset's event window."""
    active = readings.loc[alerted].sort_values(["asset_id", "timestamp"])
    starts = active.loc[active.groupby("asset_id")["timestamp"].diff().ne(HOUR)]
    onset = starts["asset_id"].map(intervals["degradation_onset"])
    maintenance = starts["asset_id"].map(intervals["maintenance"])
    false_episodes = int(starts["timestamp"].lt(onset).sum())
    matched = starts.loc[starts["timestamp"].ge(onset) & starts["timestamp"].lt(maintenance)]
    first = matched.groupby("asset_id")["timestamp"].min()
    delays = (first - intervals.loc[first.index, "degradation_onset"]) / HOUR
    healthy_days = int((~readings["degraded"]).sum()) / 24
    return {
        "events_detected": len(first),
        "events_total": len(intervals),
        "event_recall": len(first) / len(intervals),
        "false_alert_episodes": false_episodes,
        "healthy_asset_days": healthy_days,
        "false_alerts_per_healthy_asset_day": false_episodes / healthy_days,
        "median_detection_delay_hours": float(delays.median()) if len(delays) else None,
    }


def run_benchmark(seeds=None, days=60, assets=12):
    """Generate independent cohorts and evaluate frozen detectors on one final cohort."""
    seeds = SEEDS if seeds is None else seeds
    if seeds.keys() != SEEDS.keys() or len(set(seeds.values())) != 3:
        raise ValueError("Use distinct training, validation and test seeds")

    def simulate(cohort):
        telemetry, events = make_degradation_dataset(days=days, assets=assets, seed=seeds[cohort])
        return prepare_run(telemetry, events, cohort)

    train, train_events = simulate("training")
    healthy = train.loc[train["timestamp"].lt(train["asset_id"].map(train_events["degradation_onset"]))]
    detector = DegradationDetector().fit(healthy)
    validation, validation_events = simulate("validation")
    validation_labels = evaluation_readings(validation, validation_events)["degraded"]
    validation_scores = detector.score(validation).loc[validation_labels.index]
    thresholds = {
        name: choose_threshold(validation_labels, validation_scores[name]) for name in METHODS
    }

    test, test_events = simulate("test")
    test_rows = evaluation_readings(test, test_events)
    test_scores = detector.score(test).loc[test_rows.index]
    results = {}
    for name, threshold in thresholds.items():
        alerted = test_scores[name].ge(threshold)
        results[name] = {
            "threshold": threshold,
            "scored_readings": int(test_scores[name].notna().sum()),
            "healthy_readings_alerted_fraction": float(alerted[~test_rows["degraded"]].mean()),
            **evaluate(test_rows["degraded"], alerted),
            **event_metrics(test_rows, alerted, test_events),
        }
    return {
        "seeds": dict(seeds),
        "days_per_run": days,
        "assets_per_run": assets,
        "healthy_training_readings": len(healthy),
        "validation_readings": len(validation_labels),
        "test_readings": len(test_rows),
        "methods": results,
    }


if __name__ == "__main__":
    result = json.dumps(run_benchmark(), indent=2) + "\n"
    output = ROOT / "outputs" / "degradation_metrics.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(result)
    print(result, end="")
