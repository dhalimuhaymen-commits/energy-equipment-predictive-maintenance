import pandas as pd

from src.generate_degradation_data import SENSOR_COLUMNS, make_degradation_dataset


def test_telemetry_shape_and_columns():
    telemetry, _ = make_degradation_dataset(days=3, assets=4)
    assert telemetry.shape == (3 * 24 * 4, 9)
    assert telemetry.columns.tolist() == ["timestamp", "asset_id", "load_fraction", *SENSOR_COLUMNS]
    assert telemetry["asset_id"].nunique() == 4
    assert telemetry["load_fraction"].between(0.25, 1).all()


def test_seed_reproduces_both_tables():
    first = make_degradation_dataset(days=4, assets=3, seed=7)
    repeat = make_degradation_dataset(days=4, assets=3, seed=7)
    different = make_degradation_dataset(days=4, assets=3, seed=8)
    for original, same_seed, different_seed in zip(first, repeat, different):
        pd.testing.assert_frame_equal(original, same_seed)
        assert not original.equals(different_seed)


def test_timestamps_are_hourly_and_unique_per_asset():
    telemetry, _ = make_degradation_dataset(days=3, assets=4)
    expected = pd.date_range("2026-01-01", periods=72, freq="h", name="timestamp")
    assert telemetry["timestamp"].is_monotonic_increasing
    assert not telemetry.duplicated(["asset_id", "timestamp"]).any()
    for _, asset in telemetry.groupby("asset_id"):
        pd.testing.assert_index_equal(pd.DatetimeIndex(asset["timestamp"]), expected)


def test_event_log_matches_telemetry():
    telemetry, events = make_degradation_dataset(days=10, assets=6)
    assert events.columns.tolist() == ["timestamp", "asset_id", "event_type", "severity"]
    assert len(events) == 12
    assert set(events["asset_id"]) == set(telemetry["asset_id"])
    assert set(events["severity"]) == {"mild", "moderate", "severe"}
    event_keys = pd.MultiIndex.from_frame(events[["timestamp", "asset_id"]])
    telemetry_keys = pd.MultiIndex.from_frame(telemetry[["timestamp", "asset_id"]])
    assert event_keys.isin(telemetry_keys).all()
    for _, asset_events in events.groupby("asset_id"):
        assert asset_events["event_type"].tolist() == ["degradation_onset", "maintenance"]
        assert asset_events["timestamp"].iloc[0] < asset_events["timestamp"].iloc[1]
        assert asset_events["severity"].nunique() == 1


def test_missing_measurements_leave_rows_and_other_values_intact():
    with_missing, events = make_degradation_dataset(days=10, assets=3, seed=12)
    complete, complete_events = make_degradation_dataset(days=10, assets=3, seed=12, missing_rate=0)
    missing = with_missing[SENSOR_COLUMNS].isna()
    assert missing.any().all()
    assert 0.003 < missing.to_numpy().mean() < 0.02
    assert not with_missing[["timestamp", "asset_id", "load_fraction"]].isna().any().any()

    pd.testing.assert_frame_equal(with_missing, complete.mask(with_missing.isna()))
    pd.testing.assert_frame_equal(events, complete_events)
