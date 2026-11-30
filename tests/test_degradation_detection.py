import pandas as pd
import pytest

from src import detect_degradation as detection
from src.generate_degradation_data import make_degradation_dataset


def trained_fixture():
    telemetry, log = make_degradation_dataset(days=12, assets=3, missing_rate=0)
    readings, intervals = detection.prepare_run(telemetry, log, "training")
    healthy = readings["timestamp"].lt(readings["asset_id"].map(intervals["degradation_onset"]))
    return detection.DegradationDetector().fit(readings.loc[healthy]), readings


def test_scores_use_only_current_and_past_sensors_per_asset():
    detector, readings = trained_fixture()
    first_asset = readings["asset_id"].iloc[0]
    cutoff = pd.Timestamp("2026-01-06")
    prefix = readings["asset_id"].eq(first_asset) & readings["timestamp"].le(cutoff)
    changed = readings.assign(severity="severe", degradation_label=1, event_timestamp=cutoff)
    changed.loc[~prefix, ["voltage_v", "power_kw"]] = 1
    expected = detector.score(readings)
    pd.testing.assert_frame_equal(expected.loc[prefix], detector.score(changed).loc[prefix])
    pd.testing.assert_frame_equal(expected.loc[prefix], detector.score(readings.loc[prefix]))
    assert detector.forest.feature_names_in_.tolist() == ["voltage_deficit", "power_deficit"]


def test_complete_episodes_and_disjoint_cohorts():
    cohorts = []
    for name, seed in detection.SEEDS.items():
        telemetry, log = make_degradation_dataset(days=10, assets=3, seed=seed)
        readings, intervals = detection.prepare_run(telemetry, log, name)
        cohorts.append(set(readings["asset_id"]))
        rows = detection.evaluation_readings(readings, intervals)
        observed_hours = rows.groupby("asset_id")["degraded"].sum()
        expected_hours = (intervals["maintenance"] - intervals["degradation_onset"]) / detection.HOUR
        assert observed_hours.to_dict() == expected_hours.to_dict()
        with pytest.raises(ValueError, match="whole degradation episode"):
            detection.prepare_run(telemetry.loc[telemetry["timestamp"].lt(log["timestamp"].min())], log, name)
    assert len(set.union(*cohorts)) == sum(map(len, cohorts))
    with pytest.raises(ValueError, match="distinct"):
        detection.run_benchmark({"training": 42, "validation": 42, "test": 44})


def test_missing_values_do_not_borrow_future_or_other_sensor_values():
    detector, readings = trained_fixture()
    asset_rows = readings.index[readings["asset_id"].eq(readings["asset_id"].iloc[0])]
    no_voltage, no_power = asset_rows[120:122]
    readings.loc[no_voltage, "voltage_v"] = None
    readings.loc[no_power, "power_kw"] = None
    scores = detector.score(readings)
    assert scores.loc[no_voltage].isna().all()
    assert pd.isna(scores.at[no_power, "isolation_forest"])
    assert scores.loc[no_power, ["voltage_threshold", "voltage_trend"]].notna().all()
    assert scores.loc[asset_rows[0:54], "voltage_trend"].isna().all()


def test_reading_and_event_metrics():
    timestamps = pd.date_range("2026-01-01", periods=10, freq="h")
    rows = pd.DataFrame({"asset_id": "a", "timestamp": timestamps[:9]})
    rows["degraded"] = rows["timestamp"].ge(timestamps[3])
    intervals = pd.DataFrame(
        {"degradation_onset": [timestamps[3]], "maintenance": [timestamps[9]]}, index=["a"]
    )
    alerts = pd.Series([False, False, True, True, False, True, True, False, False])
    report = detection.evaluate(rows["degraded"], alerts)
    assert report["confusion_matrix"] == [[2, 1], [3, 3]]
    assert report["precision"] == 0.75
    assert report["recall"] == 0.5
    assert report["f1"] == 0.6
    events = detection.event_metrics(rows, alerts, intervals)
    assert events["event_recall"] == 1
    assert events["false_alerts_per_healthy_asset_day"] == 8
    assert events["median_detection_delay_hours"] == 2  # The alert spanning onset earns no credit.
    missed = detection.event_metrics(rows, alerts & rows["timestamp"].lt(timestamps[5]), intervals)
    assert missed["event_recall"] == 0
    assert missed["median_detection_delay_hours"] is None


def test_benchmark_reproducibility_and_test_independence(monkeypatch):
    settings = {"days": 12, "assets": 3}
    original = detection.run_benchmark(**settings)
    assert detection.run_benchmark(**settings) == original

    def change_test_only(*args, **kwargs):
        readings, events = make_degradation_dataset(*args, **kwargs)
        if kwargs["seed"] == detection.SEEDS["test"]:
            readings["voltage_v"] = float("nan")
        return readings, events

    monkeypatch.setattr(detection, "make_degradation_dataset", change_test_only)
    changed = detection.run_benchmark(**settings)
    for name in detection.METHODS:
        assert changed["methods"][name]["threshold"] == original["methods"][name]["threshold"]
        assert changed["methods"][name]["scored_readings"] == 0
        assert changed["methods"][name]["recall"] == 0
