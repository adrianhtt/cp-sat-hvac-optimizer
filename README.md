# cp-sat-hvac-optimizer

**Exact, scalable HVAC setpoint optimization by encoding a gradient-boosted energy model as an integer program.**

Picking the zone temperature setpoints that minimize a building's energy use is a search over a combinatorial space. The common production approach is **Bayesian optimization** (a sample-efficient black-box search). This project shows that reformulating the same problem as a **constraint program solved with Google OR-Tools CP-SAT** is *provably optimal*, an order of magnitude *faster*, and scales to setpoint spaces far too large to enumerate.

> Clean-room project on synthetic data. It mirrors, without any client code or data, a production HVAC optimization system I built where the per-cycle optimizer was moved from Bayesian search to an exact CP-SAT formulation.

## Results

Same XGBoost energy surrogate (held-out R² ≈ 0.999); each method chooses setpoints to minimize predicted kW.

**1. It's exact.** On a small problem (4 setpoints, 300 combinations) where brute force is tractable, CP-SAT matches the exhaustive-grid global optimum on **100% of decisions** (max gap `0.0` kW). The integer-program encoding is correct by construction — and there's a test that enforces it.

**2. It's faster, and provably optimal.** On a hard problem (**8 setpoints, 240,000 combinations**, too many to enumerate per decision):

| Method | Mean energy saved vs baseline | Mean solve time / decision |
|---|---|---|
| Bayesian (`skopt.gp_minimize`, 50 calls) | 14.41% | 6,074 ms |
| **CP-SAT (exact)** | **14.45%** | **141 ms** |

CP-SAT is **~43× faster** and returns the provably global optimum; the sampled Bayesian search is sub-optimal on **15%** of decisions.

**3. It scales.** CP-SAT solve time stays roughly flat as the search space explodes past what brute force could ever enumerate:

| Tunable setpoints | Brute-force combinations | CP-SAT solve time |
|---|---|---|
| 3 | 140 | 165 ms |
| 7 | 60,000 | 219 ms |
| 11 | 41,472,000 | 215 ms |
| 13 | **3,048,192,000** | 243 ms |

![Solve time](results/solve_time.png)
![CP-SAT vs Bayesian](results/cpsat_vs_bayesian.png)
![Scalability](results/scalability.png)

## How it works

A gradient-boosted ensemble is piecewise-constant, so minimizing it over a discrete input grid is exact once encoded as a 0-1 integer program (see Mišić, *Optimization of Tree Ensembles*, Operations Research 2020):

- one-hot binary variables select each tunable setpoint's grid value;
- one binary variable per leaf, exactly one active per tree;
- a leaf may be active only if every split on its root-to-leaf path is satisfied by the chosen setpoints (linear linking constraints); splits on fixed context features prune incompatible leaves up front;
- the objective is the sum of active leaf values (scaled to integers, since CP-SAT is an integer solver).

The full encoding is ~80 lines in [`src/optimizers/cpsat.py`](src/optimizers/cpsat.py).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                    # proves CP-SAT == exhaustive grid search
python -m src.benchmark   # regenerates the tables + plots in results/
```

## Layout

```
src/
  data.py               synthetic building-energy dataset (nonlinear, interior optimum)
  surrogate.py          XGBoost energy surrogate
  optimizers/
    grid.py             exhaustive search (exact ground truth, small problems)
    bayesian.py         Bayesian optimization baseline (skopt)
    cpsat.py            exact 0-1 integer program via OR-Tools CP-SAT
  benchmark.py          exactness + head-to-head + scalability
tests/test_cpsat.py     CP-SAT matches exhaustive grid, setpoints stay feasible
```

## Honest notes

- Data is **synthetic** and results are **predicted** (surrogate-based), not a production A/B. The point is the *optimization method*, which transfers.
- On this smooth surface the Bayesian quality gap is small (≈0.04% mean energy); the decisive wins are **provable optimality, determinism, ~43× speed, and scaling to billions of combinations** where brute force is impossible.

## License

MIT © 2026 Adrian Hartanto
