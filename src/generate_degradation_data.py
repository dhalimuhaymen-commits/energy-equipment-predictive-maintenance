"""Generate illustrative fuel-cell-inspired telemetry and a separate event log."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SENSOR_COLUMNS = [
    "current_a",
    "voltage_v",
    "power_kw",
    "temperature_c",
    "fuel_flow_slpm",
    "air_flow_slpm",
]


def make_degradation_dataset(days=60, assets=6, seed=42, missing_rate=0.01):
    """Return hourly telemetry and simulator ground-truth events as two DataFrames."""
    if days < 2 or assets < 1:
        raise ValueError("Use at least two days and one asset")
    if not 0 <= missing_rate < 1:
        raise ValueError("missing_rate must be in [0, 1)")

    rng = np.random.default_rng(seed)
    hours = np.arange(days * 24)
    timestamps = pd.date_range("2026-01-01", periods=len(hours), freq="h")
    readings = []
    events = []

    for asset in range(assets):
        asset_id = f"FC-{asset + 1:03d}"
        # A daily cycle plus a changing daily setpoint gives sustained load changes.
        phase = rng.uniform(0, 2 * np.pi)
        daily_steps = np.repeat(rng.choice([-0.10, 0, 0.10], size=days), 24)
        load = np.clip(
            rng.uniform(0.50, 0.72)
            + rng.uniform(0.08, 0.20) * np.sin(2 * np.pi * hours / 24 + phase)
            + daily_steps
            + rng.normal(0, 0.02, len(hours)),
            0.25,
            1.0,
        )

        onset = int(len(hours) * rng.uniform(0.20, 0.45))
        maintenance = int(len(hours) * rng.uniform(0.65, 0.85))
        severity = ("mild", "moderate", "severe")[asset % 3]
        loss_range = {"mild": (0.4, 1.0), "moderate": (3.0, 6.0), "severe": (8.0, 14.0)}
        peak_loss = rng.uniform(*loss_range[severity])
        rate = peak_loss / (maintenance - onset)
        recovery = rng.uniform(0.45, 0.85)
        loss = np.clip((hours - onset) * rate, 0, peak_loss)
        # Maintenance restores part of the voltage and degradation resumes more slowly.
        loss[maintenance:] = np.minimum(
            peak_loss,
            peak_loss * (1 - recovery) + 0.35 * rate * (hours[maintenance:] - maintenance),
        )
        events.extend(
            [
                {"timestamp": timestamps[onset], "asset_id": asset_id,
                 "event_type": "degradation_onset", "severity": severity},
                {"timestamp": timestamps[maintenance], "asset_id": asset_id,
                 "event_type": "maintenance", "severity": severity},
            ]
        )

        current = rng.uniform(210, 260) * load
        voltage = rng.uniform(408, 418) - 28 * load - loss
        power = voltage * current / 1000
        ideal_sensors = np.column_stack(
            (current, voltage, power, 670 + 85 * load, 12 + 36 * load, 100 + 220 * load)
        )

        # Each measurement has an independent error and a slow, signed bias.
        noise = rng.normal(0, [0.8, 1.1, 0.45, 1.8, 0.35, 1.5], ideal_sensors.shape)
        final_bias = rng.uniform(-1, 1, len(SENSOR_COLUMNS)) * [1.8, 1.4, 0.7, 3, 0.8, 3]
        drift = np.linspace(0, 1, len(hours))[:, None] * final_bias
        measured = ideal_sensors + noise + drift
        measured[rng.random(measured.shape) < missing_rate] = np.nan

        asset_readings = pd.DataFrame(measured, columns=SENSOR_COLUMNS)
        asset_readings.insert(0, "load_fraction", load)
        asset_readings.insert(0, "asset_id", asset_id)
        asset_readings.insert(0, "timestamp", timestamps)
        readings.append(asset_readings)

    telemetry = pd.concat(readings, ignore_index=True)
    event_log = pd.DataFrame(events)
    return (
        telemetry.sort_values(["timestamp", "asset_id"], ignore_index=True),
        event_log.sort_values(["timestamp", "asset_id"], ignore_index=True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--assets", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing-rate", type=float, default=0.01)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    telemetry, events = make_degradation_dataset(args.days, args.assets, args.seed, args.missing_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = args.output_dir / "synthetic_degradation_telemetry.csv"
    events_path = args.output_dir / "synthetic_degradation_events.csv"
    telemetry.to_csv(telemetry_path, index=False)
    events.to_csv(events_path, index=False)
    print(f"Saved {len(telemetry):,} telemetry rows to {telemetry_path}")
    print(f"Saved {len(events):,} events to {events_path}")


if __name__ == "__main__":
    main()
