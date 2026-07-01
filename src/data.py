"""Synthetic building-energy dataset for HVAC setpoint optimization.

Cooling energy falls as zone setpoints rise (less cooling when the space runs
warmer), but a latent / dehumidification load rises with setpoint, creating a
U-shaped trade-off. Per-zone sensitivities plus an outdoor-temperature
interaction make the energy-minimizing *combination* of setpoints a genuine
combinatorial search rather than a trivial "warmest everywhere" corner. An
XGBoost surrogate learns this surface; the optimizers then minimize over it.

Nothing here is derived from any real building or proprietary dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CONTEXT_COLS = ["outdoor_temp", "occupancy", "hour"]


def zone_cols(n_zones: int) -> list[str]:
    return [f"setpoint_z{i + 1}" for i in range(n_zones)]


def generate(n: int = 8000, n_zones: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    outdoor = rng.uniform(26.0, 35.0, n)          # tropical outdoor temp (deg C)
    occupancy = rng.uniform(0.0, 1.0, n)          # occupied fraction
    hour = rng.integers(0, 24, n)
    setpoints = rng.integers(20, 27, size=(n, n_zones)).astype(float)  # 20..26 deg C

    # Fixed "physics" (constant across the dataset, unknown to the surrogate).
    phys = np.random.default_rng(1234)
    sens = phys.uniform(0.6, 1.4, n_zones)         # cooling sensitivity per zone
    latent = phys.uniform(0.10, 0.40, n_zones)     # dehumidification penalty per zone

    cooling = np.clip((outdoor[:, None] - setpoints) * sens, 0, None).sum(axis=1)
    latent_load = (latent * np.clip(setpoints - 23.0, 0, None) ** 2).sum(axis=1)
    occ_load = 3.0 * occupancy * (1.0 + 0.3 * np.sin(2 * np.pi * hour / 24))
    interaction = 0.06 * (outdoor - 30.0) * (setpoints.mean(axis=1) - 24.0)
    noise = rng.normal(0, 0.4, n)

    energy = 8.0 + cooling + latent_load + occ_load + interaction + noise

    df = pd.DataFrame({"outdoor_temp": outdoor, "occupancy": occupancy, "hour": hour})
    for j, col in enumerate(zone_cols(n_zones)):
        df[col] = setpoints[:, j]
    df["energy_kw"] = energy
    return df
