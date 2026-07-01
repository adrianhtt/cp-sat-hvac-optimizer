# Benchmark results

Surrogate fidelity (held-out): R2=0.999, MAE=0.555 kW.


## 1. Exactness (small problem)

On 4 setpoints (300 combinations), CP-SAT matches the exhaustive-grid optimum on **100%** of 40 decisions (max gap 0.00e+00 kW). The integer program is provably exact.


## 2. The fight (hard problem: 8 setpoints, 240,000 combinations - too many to enumerate)

| method | mean_impr_pct | median_impr_pct | mean_solve_ms |
| --- | --- | --- | --- |
| Bayesian (skopt) | 14.4110 | 12.5540 | 6,073.6850 |
| CP-SAT (exact) | 14.4460 | 12.6560 | 140.6570 |



- Bayesian is **sub-optimal on 15%** of decisions, using **0.04%** more energy than the exact optimum on average (worst case 0.68%).

- CP-SAT is **43x faster** than Bayesian and provably optimal.


## 3. Scalability

| n_zones | grid_combos | cpsat_ms | status |
| --- | --- | --- | --- |
| 3 | 140 | 165.3000 | OPTIMAL |
| 5 | 4,032 | 188.6000 | OPTIMAL |
| 7 | 60,000 | 219.3000 | OPTIMAL |
| 9 | 614,400 | 185.5000 | OPTIMAL |
| 11 | 41,472,000 | 215.3000 | OPTIMAL |
| 13 | 3,048,192,000 | 243.2000 | OPTIMAL |


_Total benchmark runtime: 378s._
