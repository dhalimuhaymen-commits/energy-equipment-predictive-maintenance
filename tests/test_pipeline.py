import json

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from src.generate_data import make_dataset, SENSORS
from src.train_model import evaluate, run_training, select_threshold, split_data


def test_dataset_is_reproducible():
    first = make_dataset(days=5, machines=2, seed=7)
    second = make_dataset(days=5, machines=2, seed=7)
    assert first.equals(second)
    assert len(first) == 5 * 24 * 2
    assert set(first.anomaly_label.unique()).issubset({0, 1})
    assert not first[SENSORS].isna().any().any()


def test_training_produces_predictions_and_metrics(tmp_path):
    data_path = tmp_path / "data.csv"
    make_dataset(days=20, machines=3).to_csv(data_path, index=False)
    output = tmp_path / "outputs"
    metrics = run_training(data_path, output)
    assert metrics["test_rows"] > 0
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert (output / "metrics.json").exists()
    assert (output / "model.joblib").exists()
    assert (output / "test_predictions.csv").exists()

    predictions = pd.read_csv(output / "test_predictions.csv", parse_dates=["timestamp"])
    assert predictions["timestamp"].min() == pd.Timestamp(metrics["test_start_inclusive"])
    for prediction, report in [
        ("predicted_anomaly", metrics),
        ("baseline_predicted_anomaly", metrics["baseline"]),
    ]:
        expected = evaluate(predictions["anomaly_label"], predictions[prediction])
        assert all(report[key] == value for key, value in expected.items())
    assert json.loads((output / "metrics.json").read_text()) == metrics


def test_split_is_chronological_and_keeps_complete_episodes():
    data = make_dataset().sample(frac=1, random_state=7)
    train, validation, test = split_data(data)

    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()
    assert [len(part) for part in (train, validation, test)] == [720, 1620, 1260]
    assert [part["anomaly_label"].sum() for part in (train, validation, test)] == [0, 110, 110]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("2026-01-06 23:00", "2026-01-07 00:00"),
        ("2026-01-20 11:00", "2026-01-20 12:00"),
    ],
)
def test_split_rejects_boundary_inside_fault_episode(before, after):
    data = make_dataset()
    crossing = data["equipment_id"].eq("EQ-001") & data["timestamp"].isin(
        [pd.Timestamp(before), pd.Timestamp(after)]
    )
    data.loc[crossing, "anomaly_label"] = 1

    with pytest.raises(ValueError, match="would split a fault episode"):
        split_data(data)


def test_fit_uses_only_healthy_training_sensor_columns(tmp_path, monkeypatch):
    data = make_dataset()
    data["unapproved_feature"] = data["anomaly_label"]
    data.loc[0, "anomaly_label"] = 1
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    output = tmp_path / "output"

    original_fit = IsolationForest.fit

    def check_fit(model, features):
        historical = data["timestamp"].lt(pd.Timestamp("2026-01-07"))
        expected = data.loc[historical & data["anomaly_label"].eq(0), SENSORS]
        pd.testing.assert_frame_equal(features, expected, check_exact=False)
        return original_fit(model, features)

    monkeypatch.setattr(IsolationForest, "fit", check_fit)
    run_training(path, output)
    assert joblib.load(output / "model.joblib").feature_names_in_.tolist() == SENSORS


def test_changing_test_data_does_not_change_thresholds(tmp_path):
    data = make_dataset()
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    original = run_training(path, tmp_path / "original")

    test_start = pd.Timestamp(original["test_start_inclusive"])
    test_rows = data["timestamp"].ge(test_start)
    data.loc[test_rows, "temperature_c"] = 1000
    data.loc[test_rows, "anomaly_label"] = 0
    data.to_csv(path, index=False)
    changed = run_training(path, tmp_path / "changed")

    assert changed["isolation_forest_threshold"] == original["isolation_forest_threshold"]
    assert changed["baseline"]["threshold"] == original["baseline"]["threshold"]
    assert changed["baseline"]["confusion_matrix"] == [[0, 1260], [0, 0]]


def test_metric_calculations():
    report = evaluate([0, 0, 0, 1, 1, 1], [0, 1, 1, 0, 1, 1])
    assert report["confusion_matrix"] == [[1, 2], [1, 2]]
    assert report["precision"] == pytest.approx(2 / 4)
    assert report["recall"] == pytest.approx(2 / 3)
    assert report["f1"] == pytest.approx(4 / 7)
    assert evaluate([0], [0])["confusion_matrix"] == [[1, 0], [0, 0]]
    assert evaluate([0], [0])["f1"] == 0


def test_threshold_maximizes_f1_and_breaks_ties_at_higher_score():
    actual = [1, 0, 0, 1]
    scores = [0.1, 0.2, 0.3, 0.4]
    # Both extremes give F1 of 2/3. The higher cutoff makes fewer alerts.
    assert select_threshold(actual, scores) == 0.4
    with pytest.raises(ValueError, match="both healthy and fault"):
        select_threshold([0, 0], [0.1, 0.2])
