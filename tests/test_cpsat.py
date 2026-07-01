"""The key correctness guarantee: the CP-SAT integer-program encoding returns
exactly the same optimum as exhaustive grid search."""
from __future__ import annotations

import pytest

from src.data import generate, zone_cols
from src.optimizers import cpsat, grid
from src.optimizers.grid import candidate_values
from src.surrogate import train


@pytest.fixture(scope="module")
def trained():
    n_zones = 4
    df = generate(n=3000, n_zones=n_zones, seed=1)
    model, _fid, X_te = train(df, n_zones, seed=1)
    return model, X_te, n_zones


def test_cpsat_matches_exhaustive_grid(trained):
    model, X_te, n_zones = trained
    tunable = zone_cols(n_zones)
    for i in range(15):
        row = X_te.iloc[i]
        g = grid.optimize(model, row, tunable, n_zones)
        c = cpsat.optimize(model, row, tunable, n_zones)
        assert c["status"] in ("OPTIMAL", "FEASIBLE")
        assert abs(g["f_opt"] - c["f_opt"]) < 1e-4, (i, g["f_opt"], c["f_opt"])


def test_setpoints_are_feasible(trained):
    model, X_te, n_zones = trained
    tunable = zone_cols(n_zones)
    row = X_te.iloc[0]
    cand = candidate_values(row, tunable)
    c = cpsat.optimize(model, row, tunable, n_zones)
    for f in tunable:
        assert c["setpoints"][f] in cand[f]
