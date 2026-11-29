"""Create reproducible SIMULATED equipment telemetry for a learning portfolio.

This is NOT real data and is NOT a validated failure prediction system.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SENSORS = ["temperature_c", "vibration_mm_s", "pressure_bar", "voltage_v", "power_kw"]


def make_dataset(days=30, machines=5, seed=42):
    """Return hourly sensor measurements; 1 in anomaly_label means simulated fault."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-01-01", periods=24 * days, freq="h")
    rows = []
    for machine in range(1, machines + 1):
        # Fault periods start at different times for each machine; no external dataset used.
        fault = np.zeros(len(times), dtype=int)
        for start in [int(len(times) * 0.28) + machine * 2,
                      int(len(times) * 0.78) + machine * 3]:
            fault[start:min(start + 22, len(times))] = 1
        for i, timestamp in enumerate(times):
            hour = timestamp.hour
            load = 0.5 + 0.2 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 0.04)
            is_fault = fault[i]
            rows.append({
                "timestamp": timestamp,
                "equipment_id": f"EQ-{machine:03d}",
                "temperature_c": 63 + 10 * load + rng.normal(0, 1.2) + 13 * is_fault,
                "vibration_mm_s": 2.2 + 0.7 * load + rng.normal(0, .16) + 2.5 * is_fault,
                "pressure_bar": 8.3 + 0.5 * load + rng.normal(0, .13) - 1.8 * is_fault,
                "voltage_v": 400 + rng.normal(0, 2.5) - 9 * is_fault,
                "power_kw": 90 + 25 * load + rng.normal(0, 2) + 12 * is_fault,
                "anomaly_label": int(is_fault),
            })
    return pd.DataFrame(rows).sort_values(["timestamp", "equipment_id"]).reset_index(drop=True)


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "data" / "synthetic_equipment.csv"
    target.parent.mkdir(exist_ok=True)
    df = make_dataset()
    df.to_csv(target, index=False)
    print(f"Saved {len(df):,} simulated records to {target}")
