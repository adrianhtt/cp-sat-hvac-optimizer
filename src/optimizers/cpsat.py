"""Exact setpoint optimization by encoding the XGBoost ensemble as a 0-1
integer program, solved with Google OR-Tools CP-SAT.

Idea (see Misic, "Optimization of Tree Ensembles", Operations Research 2020):
a gradient-boosted ensemble is piecewise-constant, so minimizing it over a
discrete input grid is exact once you encode it as an integer program:

  * one-hot binary variables select each tunable setpoint's grid value;
  * one binary variable per leaf, exactly one active per tree;
  * a leaf may be active only if every split on its root-to-leaf path is
    satisfied by the chosen setpoints (linear "linking" constraints); splits on
    fixed context features prune incompatible leaves up front;
  * the objective is the sum of active leaf values (scaled to integers, since
    CP-SAT is an integer solver).

The result is the provably global optimum over the same grid the other methods
search, and it scales to setpoint spaces far too large to enumerate.
"""
from __future__ import annotations

import time

import pandas as pd
from ortools.sat.python import cp_model

from src.optimizers.grid import candidate_values
from src.surrogate import feature_cols

SCALE = 10 ** 6  # float leaf values -> integers for CP-SAT


def _parse_trees(model):
    # Tree structure is identical across decisions, so parse the booster once and
    # cache it on the model object (tied to the model's lifetime, no id() collisions).
    cached = getattr(model, "_cpsat_trees", None)
    if cached is None:
        df = model.get_booster().trees_to_dataframe()
        cached = {tid: {r["ID"]: r for _, r in g.iterrows()} for tid, g in df.groupby("Tree")}
        try:
            model._cpsat_trees = cached
        except Exception:
            pass
    return cached


def _leaf_paths(nodes):
    """Return (leaf_value, [(feature, threshold, went_left), ...]) for each leaf."""
    root = next(nid for nid, r in nodes.items() if r["Node"] == 0)
    out = []

    def walk(nid, conds):
        r = nodes[nid]
        if r["Feature"] == "Leaf":
            out.append((float(r["Gain"]), list(conds)))
            return
        feat, thr = r["Feature"], float(r["Split"])
        walk(r["Yes"], conds + [(feat, thr, True)])   # XGBoost: feature < threshold -> Yes (left)
        walk(r["No"], conds + [(feat, thr, False)])

    walk(root, [])
    return out


def optimize(model, row, tunable, n_zones, time_limit=10, max_change=2, step=1, **_):
    t0 = time.time()
    cand = candidate_values(row, tunable, max_change=max_change, step=step)
    tun = list(cand)
    tset = set(tun)
    fixed = {f: float(row[f]) for f in feature_cols(n_zones) if f not in tset}
    trees = _parse_trees(model)

    m = cp_model.CpModel()
    z = {f: [m.NewBoolVar(f"z_{f}_{k}") for k in range(len(cand[f]))] for f in tun}
    for f in tun:
        m.AddExactlyOne(z[f])

    obj = []
    leaf_id = 0
    for _tid, nodes in trees.items():
        leaf_vars = []
        for lval, conds in _leaf_paths(nodes):
            allowed = {f: set(range(len(cand[f]))) for f in tun}
            ok = True
            for feat, thr, went_left in conds:
                if feat in tset:
                    allowed[feat] &= {k for k, v in enumerate(cand[feat]) if (v < thr) == went_left}
                    if not allowed[feat]:
                        ok = False
                        break
                elif (fixed[feat] < thr) != went_left:
                    ok = False
                    break
            if not ok:
                continue
            lv = m.NewBoolVar(f"leaf_{leaf_id}")
            leaf_id += 1
            leaf_vars.append(lv)
            for f in tun:
                if allowed[f] != set(range(len(cand[f]))):
                    m.Add(lv <= sum(z[f][k] for k in allowed[f]))
            obj.append(int(round(lval * SCALE)) * lv)
        m.AddExactlyOne(leaf_vars)

    m.Minimize(sum(obj))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    status = solver.Solve(m)

    sp = {
        f: cand[f][next(k for k in range(len(cand[f])) if solver.Value(z[f][k]) == 1)]
        for f in tun
    }
    base = row[feature_cols(n_zones)].to_dict()
    base.update(sp)
    f_opt = float(model.predict(pd.DataFrame([base])[feature_cols(n_zones)])[0])
    return {
        "method": "CP-SAT (exact)",
        "setpoints": sp,
        "f_opt": f_opt,
        "status": solver.StatusName(status),
        "solve_time": time.time() - t0,
    }
