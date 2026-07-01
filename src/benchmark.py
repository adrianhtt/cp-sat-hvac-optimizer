"""Benchmark the three optimizers.

Three parts:
  1. Exactness  - on a small problem, prove CP-SAT == exhaustive grid search.
  2. The fight  - on a hard problem (many setpoints, grid infeasible to enumerate),
                  measure how much energy Bayesian leaves on the table vs the exact
                  CP-SAT optimum, and how much faster CP-SAT is.
  3. Scalability - CP-SAT solve time as the search space grows past a million points.

Run:  python -m src.benchmark   (writes tables + plots to ./results/)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import generate, zone_cols  # noqa: E402
from src.optimizers import bayesian, cpsat, grid  # noqa: E402
from src.optimizers.grid import candidate_values  # noqa: E402
from src.surrogate import feature_cols, train  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BAYES = "Bayesian (skopt)"
CPSAT = "CP-SAT (exact)"


def _df_to_md(df, index=True):
    df = df.reset_index() if index else df.copy()
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (bool, str)):
                cells.append(str(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:,.4f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _baseline(model, row, n_zones):
    return float(model.predict(row[feature_cols(n_zones)].to_frame().T)[0])


def exactness_check(n_zones=4, n_rows=40, seed=0, max_change=2):
    df = generate(n=8000, n_zones=n_zones, seed=seed)
    model, _fid, X_te = train(df, n_zones, seed=seed)
    tun = zone_cols(n_zones)
    rows = X_te.sample(min(n_rows, len(X_te)), random_state=seed).reset_index(drop=True)
    gaps, combos = [], None
    for i in range(len(rows)):
        row = rows.iloc[i]
        g = grid.optimize(model, row, tun, n_zones, max_change=max_change)
        c = cpsat.optimize(model, row, tun, n_zones, max_change=max_change)
        gaps.append(abs(g["f_opt"] - c["f_opt"]))
        combos = g["n_evals"]
    gaps = np.array(gaps)
    return {"n_zones": n_zones, "n_rows": len(rows), "grid_combos": combos,
            "match_pct": float((gaps < 1e-6).mean() * 100), "max_gap_kw": float(gaps.max())}


def main_compare(n_zones=8, n_rows=60, n_calls=50, seed=0, max_change=3):
    df = generate(n=9000, n_zones=n_zones, seed=seed)
    model, fid, X_te = train(df, n_zones, seed=seed)
    tun = zone_cols(n_zones)
    rows = X_te.sample(min(n_rows, len(X_te)), random_state=seed).reset_index(drop=True)
    recs = []
    for i in range(len(rows)):
        row = rows.iloc[i]
        base = _baseline(model, row, n_zones)
        for mod in (cpsat, bayesian):
            kw = {"max_change": max_change}
            if mod is bayesian:
                kw["n_calls"] = n_calls
            r = mod.optimize(model, row, tun, n_zones, **kw)
            recs.append({"row": i, "method": r["method"], "f_opt": r["f_opt"],
                         "solve_time": r["solve_time"], "baseline": base,
                         "improvement_pct": 100.0 * (base - r["f_opt"]) / base})
    return fid, pd.DataFrame(recs)


def scalability(zone_list=(3, 5, 7, 9, 11, 13), seed=0):
    recs = []
    for nz in zone_list:
        df = generate(n=6000, n_zones=nz, seed=seed)
        model, _, X_te = train(df, nz, seed=seed)
        tun = zone_cols(nz)
        row = X_te.iloc[0]
        combos = int(np.prod([len(v) for v in candidate_values(row, tun).values()]))
        r = cpsat.optimize(model, row, tun, nz)
        recs.append({"n_zones": nz, "grid_combos": combos,
                     "cpsat_ms": 1000 * r["solve_time"], "status": r["status"]})
    return pd.DataFrame(recs)


def _plots(res, scal):
    piv = res.pivot_table(index="row", columns="method", values="f_opt")
    st = res.groupby("method")["solve_time"].mean()

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar([BAYES, CPSAT], [st[BAYES] * 1000, st[CPSAT] * 1000], color=["#f4a261", "#2a9d8f"])
    ax.set_yscale("log"); ax.set_ylabel("mean solve time per decision (ms, log)")
    ax.set_title("Solve time (lower is better)")
    plt.tight_layout(); plt.savefig(RESULTS / "solve_time.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(piv[BAYES], piv[CPSAT], s=18, alpha=0.55, color="#264653")
    lim = [piv[[BAYES, CPSAT]].min().min(), piv[[BAYES, CPSAT]].max().max()]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("Bayesian: energy (kW)"); ax.set_ylabel("CP-SAT: energy (kW)")
    ax.set_title("Achieved optimum per decision\n(CP-SAT is exact; points above line = Bayesian worse)")
    plt.tight_layout(); plt.savefig(RESULTS / "cpsat_vs_bayesian.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(scal["n_zones"], scal["grid_combos"], "o-", color="#bdbdbd", label="brute-force combinations")
    ax.set_yscale("log"); ax.set_xlabel("number of tunable setpoints"); ax.set_ylabel("grid combinations (log)")
    ax2 = ax.twinx()
    ax2.plot(scal["n_zones"], scal["cpsat_ms"], "s-", color="#2a9d8f", label="CP-SAT solve (ms)")
    ax2.set_ylabel("CP-SAT solve time (ms)")
    ax.set_title("Scalability: brute force explodes, CP-SAT stays flat")
    plt.tight_layout(); plt.savefig(RESULTS / "scalability.png", dpi=130); plt.close()


def main():
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    exact = exactness_check()
    fid, res = main_compare()
    scal = scalability()

    piv = res.pivot_table(index="row", columns="method", values="f_opt")
    gap = piv[BAYES] - piv[CPSAT]  # CP-SAT is exact, so gap >= 0
    st = res.groupby("method")["solve_time"].mean()
    summary = res.groupby("method").agg(
        mean_impr_pct=("improvement_pct", "mean"),
        median_impr_pct=("improvement_pct", "median"),
        mean_solve_ms=("solve_time", lambda s: 1000 * s.mean()),
    ).reindex([BAYES, CPSAT])

    payload = {
        "surrogate": fid,
        "exactness": exact,
        "hard_problem": {
            "n_zones": 8, "n_decisions": int(res["row"].nunique()),
            "search_space": int(np.prod([len(v) for v in candidate_values(
                generate(9000, 8, 0).iloc[0], zone_cols(8)).values()])),
            "bayesian_suboptimal_pct": float((gap > 1e-6).mean() * 100),
            "bayesian_mean_gap_pct": float((100 * gap / piv[CPSAT]).mean()),
            "bayesian_worst_gap_pct": float((100 * gap / piv[CPSAT]).max()),
            "speedup_cpsat_vs_bayesian": float(st[BAYES] / st[CPSAT]),
        },
        "summary": json.loads(summary.round(4).to_json(orient="index")),
        "scalability": scal.to_dict(orient="records"),
        "runtime_s": round(time.time() - t0, 1),
    }
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2))
    _plots(res, scal)

    hp = payload["hard_problem"]
    md = [
        "# Benchmark results\n",
        f"Surrogate fidelity (held-out): R2={fid['r2']:.3f}, MAE={fid['mae']:.3f} kW.\n",
        "\n## 1. Exactness (small problem)\n",
        f"On {exact['n_zones']} setpoints ({exact['grid_combos']:,} combinations), CP-SAT matches the "
        f"exhaustive-grid optimum on **{exact['match_pct']:.0f}%** of {exact['n_rows']} decisions "
        f"(max gap {exact['max_gap_kw']:.2e} kW). The integer program is provably exact.\n",
        "\n## 2. The fight (hard problem: 8 setpoints, "
        f"{hp['search_space']:,} combinations - too many to enumerate)\n",
        _df_to_md(summary.round(3)),
        "\n",
        f"\n- Bayesian is **sub-optimal on {hp['bayesian_suboptimal_pct']:.0f}%** of decisions, using "
        f"**{hp['bayesian_mean_gap_pct']:.2f}%** more energy than the exact optimum on average "
        f"(worst case {hp['bayesian_worst_gap_pct']:.2f}%).",
        f"\n- CP-SAT is **{hp['speedup_cpsat_vs_bayesian']:.0f}x faster** than Bayesian and provably optimal.\n",
        "\n## 3. Scalability\n",
        _df_to_md(scal.assign(grid_combos=scal["grid_combos"], cpsat_ms=scal["cpsat_ms"].round(1)), index=False),
        f"\n\n_Total benchmark runtime: {payload['runtime_s']:.0f}s._\n",
    ]
    (RESULTS / "results.md").write_text("\n".join(md))
    print("\n".join(md))
    return payload


if __name__ == "__main__":
    main()
