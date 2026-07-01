"""Exhaustive grid search over the discretized setpoint space.

This is the ground-truth global optimum on the grid: it evaluates every feasible
setpoint combination. Correct by construction, but the number of combinations
grows exponentially in the number of tunable setpoints, so it is only tractable
for small problems. We use it to *prove* the CP-SAT encoding is exact.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from src.surrogate import feature_cols


def candidate_values(row, tunable, lo=20, hi=26, max_change=3, step=1):
    """Discrete, feasible values per setpoint: within [lo, hi] and within
    +/- max_change of the current value (a rate limit)."""
    cand = {}
    for f in tunable:
        cur = float(row[f])
        vals = np.arange(max(lo, cur - max_change), min(hi, cur + max_change) + 1e-9, step)
        cand[f] = [float(v) for v in vals]
    return cand


def optimize(model, row, tunable, n_zones, max_change=2, step=1, **_):
    t0 = time.time()
    cand = candidate_values(row, tunable, max_change=max_change, step=step)
    keys = list(cand)
    combos = list(itertools.product(*[cand[k] for k in keys]))

    base = row[feature_cols(n_zones)].to_frame().T.astype(float)
    X = pd.concat([base] * len(combos), ignore_index=True)
    for i, k in enumerate(keys):
        X[k] = [c[i] for c in combos]
    preds = model.predict(X[feature_cols(n_zones)])

    j = int(np.argmin(preds))
    sp = {k: combos[j][i] for i, k in enumerate(keys)}
    return {
        "method": "Grid (exhaustive)",
        "setpoints": sp,
        "f_opt": float(preds[j]),
        "n_evals": len(combos),
        "solve_time": time.time() - t0,
    }
