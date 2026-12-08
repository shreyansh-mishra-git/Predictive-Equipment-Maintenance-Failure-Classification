from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "equipment_data.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"

SENSOR_COLUMNS = ["temperature", "vibration", "rpm", "torque"]
FAULT_LABELS = ["Normal", "Bearing Fault", "Thermal Fault", "Power Fault"]

def generate_dataset(n_samples=4000, random_state=42):
    """Generate reproducible synthetic industrial telemetry for an academic demo."""
    rng = np.random.default_rng(random_state)
    labels = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.58, 0.16, 0.14, 0.12])

    temperature = rng.normal(68, 7, n_samples)
    vibration = rng.normal(2.2, 0.65, n_samples)
    rpm = rng.normal(1800, 230, n_samples)
    torque = rng.normal(105, 16, n_samples)

    # Fault signatures are deliberately distinct but overlapping, as in noisy telemetry.
    bearing = labels == 1
    temperature[bearing] += rng.normal(4, 3, bearing.sum())
    vibration[bearing] += rng.normal(5.0, 1.1, bearing.sum())
    rpm[bearing] += rng.normal(-80, 140, bearing.sum())
    torque[bearing] += rng.normal(8, 14, bearing.sum())

    thermal = labels == 2
    temperature[thermal] += rng.normal(29, 6, thermal.sum())
    vibration[thermal] += rng.normal(0.8, 0.7, thermal.sum())
    rpm[thermal] += rng.normal(-30, 180, thermal.sum())
    torque[thermal] += rng.normal(5, 15, thermal.sum())

    power = labels == 3
    temperature[power] += rng.normal(8, 4, power.sum())
    vibration[power] += rng.normal(1.2, 0.8, power.sum())
    rpm[power] += rng.normal(-420, 180, power.sum())
    torque[power] += rng.normal(55, 18, power.sum())

    df = pd.DataFrame({
        "temperature": np.clip(temperature, 25, 145),
        "vibration": np.clip(vibration, 0.1, 18),
        "rpm": np.clip(rpm, 400, 4500),
        "torque": np.clip(torque, 10, 260),
        "failure": (labels != 0).astype(int),
        "fault_code": labels,
        "fault_type": [FAULT_LABELS[i] for i in labels]
    })
    return df
