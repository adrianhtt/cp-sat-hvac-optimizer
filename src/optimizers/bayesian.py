"""Bayesian optimization baseline (scikit-optimize `gp_minimize`).

A sample-efficient black-box optimizer: it treats the surrogate as opaque and
spends a fixed budget of evaluations guided by a Gaussian process. This is the
common production choice for setpoint search; here it is the incumbent that
CP-SAT is measured against.
"""
from __future__ import annotations

import time
import warnings

import pandas as pd
from skopt import gp_minimize
from skopt.space import Integer

from src.optimizers.grid import candidate_values
from src.surrogate import feature_cols


def optimize(model, row, tunable, n_zones, n_calls=60, seed=42, max_change=2, step=1, **_):
    t0 = time.time()
    cand = candidate_values(row, tunable, max_change=max_change, step=step)
    dims = [Integer(int(min(cand[f])), int(max(cand[f])), name=f) for f in tunable]
    base = row[feature_cols(n_zones)].to_dict()

    def objective(x):
        r = dict(base)
        for f, v in zip(tunable, x):
            r[f] = float(v)
        X = pd.DataFrame([r])[feature_cols(n_zones)]
        return float(model.predict(X)[0])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = gp_minimize(objective, dims, n_calls=n_calls, random_state=seed, verbose=False)

    sp = {f: float(v) for f, v in zip(tunable, res.x)}
    return {
        "method": "Bayesian (skopt)",
        "setpoints": sp,
        "f_opt": float(res.fun),
        "n_evals": n_calls,
        "solve_time": time.time() - t0,
    }
