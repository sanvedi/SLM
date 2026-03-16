"""Synthetic maintenance data generator for training and demonstration."""

import numpy as np
import pandas as pd


def generate_maintenance_data(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic equipment maintenance data.

    Simulates sensor readings from industrial equipment where certain patterns
    of temperature, vibration, pressure, and operating hours lead to failures.

    Args:
        n_samples: Number of data samples to generate.
        random_state: Random seed for reproducibility.

    Returns:
        DataFrame with sensor features and a binary maintenance_required target.
    """
    rng = np.random.RandomState(random_state)

    # Operating hours since last maintenance (0 to 2000)
    operating_hours = rng.uniform(0, 2000, n_samples)

    # Temperature (Celsius) - increases with wear
    base_temp = 60 + 0.015 * operating_hours
    temperature = base_temp + rng.normal(0, 5, n_samples)

    # Vibration (mm/s) - increases as parts degrade
    base_vibration = 1.0 + 0.003 * operating_hours
    vibration = base_vibration + rng.exponential(0.5, n_samples)

    # Pressure (PSI) - drops as seals wear
    base_pressure = 100 - 0.01 * operating_hours
    pressure = base_pressure + rng.normal(0, 3, n_samples)

    # RPM - generally stable but drifts under load
    rpm = 1500 + rng.normal(0, 50, n_samples) - 0.05 * operating_hours

    # Power consumption (kW) - rises with degradation
    power = 50 + 0.008 * operating_hours + rng.normal(0, 3, n_samples)

    # Oil quality index (0 to 1, decreases over time)
    oil_quality = np.clip(1.0 - 0.0004 * operating_hours + rng.normal(0, 0.05, n_samples), 0, 1)

    # Equipment age in years
    equipment_age = rng.uniform(0, 15, n_samples)

    # Number of previous failures (correlated with age)
    previous_failures = rng.poisson(lam=0.3 * equipment_age)

    # Determine maintenance requirement using a realistic decision boundary
    failure_score = (
        0.25 * (temperature - 60) / 30
        + 0.25 * (vibration - 1.0) / 5.0
        + 0.15 * (100 - pressure) / 30
        + 0.10 * (operating_hours / 2000)
        + 0.10 * (1.0 - oil_quality)
        + 0.10 * (power - 50) / 20
        + 0.05 * (previous_failures / 5)
    )
    failure_score += rng.normal(0, 0.08, n_samples)
    maintenance_required = (failure_score > 0.55).astype(int)

    df = pd.DataFrame({
        "operating_hours": np.round(operating_hours, 1),
        "temperature_c": np.round(temperature, 2),
        "vibration_mm_s": np.round(vibration, 3),
        "pressure_psi": np.round(pressure, 2),
        "rpm": np.round(rpm, 1),
        "power_kw": np.round(power, 2),
        "oil_quality": np.round(oil_quality, 4),
        "equipment_age_years": np.round(equipment_age, 1),
        "previous_failures": previous_failures,
        "maintenance_required": maintenance_required,
    })

    return df
