# Held-out rover evaluation

14,000 episode records from 100 maps and five planner seeds per map. Greedy shares one trajectory across all seeds and prices on each map.
Adaptive uses λ = 16. Both belief ablations use Fixed-200 at zero price and Fixed-20 at each positive price.

## Mean mission score and planning decisions

Each cell shows mean score / mean decisions that bought at least one batch.

| Price | Greedy | Fixed-20 | Fixed-60 | Fixed-200 | Adaptive | Flat belief | Posterior mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 222.92 / 0.00 | 285.96 / 16.46 | 294.22 / 16.19 | 303.52 / 15.95 | 303.40 / 15.97 | 248.93 / 21.29 | 305.05 / 16.24 |
| 0.005 | 222.92 / 0.00 | 283.03 / 15.90 | 286.22 / 14.87 | 281.00 / 12.60 | 288.31 / 15.25 | 232.62 / 19.67 | 288.57 / 15.73 |
| 0.01 | 222.92 / 0.00 | 280.90 / 15.47 | 279.34 / 13.90 | 263.29 / 10.59 | 280.86 / 15.24 | 230.02 / 19.13 | 286.16 / 15.35 |
| 0.025 | 222.92 / 0.00 | 274.99 / 14.47 | 262.19 / 11.71 | 224.78 / 7.44 | 274.62 / 14.49 | 223.51 / 17.82 | 278.97 / 14.40 |

## Paired score differences

Average the five seed differences within each map. The 95% intervals use 10,000 percentile bootstrap samples of whole maps.

| Price | Policy − comparator | Mean difference | 95% CI |
|---:|---|---:|---:|
| 0 | adaptive − fixed-200 | -0.12 | [-0.79, +0.36] |
| 0 | fixed-200 − flat-belief | +54.58 | [+42.02, +67.86] |
| 0 | fixed-200 − posterior-mean | -1.54 | [-6.04, +2.88] |
| 0.005 | adaptive − fixed-20 | +5.28 | [+0.25, +10.06] |
| 0.005 | fixed-20 − flat-belief | +50.41 | [+38.05, +63.47] |
| 0.005 | fixed-20 − posterior-mean | -5.54 | [-10.89, +0.01] |
| 0.01 | adaptive − fixed-20 | -0.04 | [-5.10, +4.78] |
| 0.01 | fixed-20 − flat-belief | +50.87 | [+38.38, +63.94] |
| 0.01 | fixed-20 − posterior-mean | -5.26 | [-10.66, +0.32] |
| 0.025 | adaptive − fixed-20 | -0.37 | [-2.46, +1.56] |
| 0.025 | fixed-20 − flat-belief | +51.48 | [+38.98, +64.62] |
| 0.025 | fixed-20 − posterior-mean | -3.98 | [-9.45, +1.68] |

## Replication on 75 fresh maps

The full estimate above includes the original 25 maps. The table below uses only seeds 100025–100099.

| Price | Policy − comparator | Mean difference | 95% CI |
|---:|---|---:|---:|
| 0 | adaptive − fixed-200 | -0.21 | [-1.07, +0.45] |
| 0 | fixed-200 − flat-belief | +55.34 | [+41.39, +70.46] |
| 0 | fixed-200 − posterior-mean | +0.10 | [-5.43, +5.35] |
| 0.005 | adaptive − fixed-20 | +6.29 | [+1.11, +11.41] |
| 0.005 | fixed-20 − flat-belief | +51.90 | [+39.14, +65.25] |
| 0.005 | fixed-20 − posterior-mean | -3.54 | [-9.39, +2.32] |
| 0.01 | adaptive − fixed-20 | -0.93 | [-6.68, +4.31] |
| 0.01 | fixed-20 − flat-belief | +51.79 | [+38.92, +65.24] |
| 0.01 | fixed-20 − posterior-mean | -3.15 | [-9.02, +2.71] |
| 0.025 | adaptive − fixed-20 | -0.18 | [-2.69, +2.10] |
| 0.025 | fixed-20 − flat-belief | +52.46 | [+39.75, +65.86] |
| 0.025 | fixed-20 − posterior-mean | -2.02 | [-7.94, +3.91] |

## Decision-flip audit

Each qualifying Greedy decision has five replays, one per planner seed. Changes in score are the 200-rollout branch minus the 20-rollout branch.

| Price | Qualifying decisions | Replays | Flip rate | Mean score change | Flips gain/tie/loss | Unchanged gain/tie/loss | Adaptive rollouts, flip / unchanged |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2671 | 13355 | 34.6% | +1.01 | 1203/2496/926 | 0/8730/0 | 200.0 / 190.8 |
| 0.005 | 2671 | 13355 | 34.6% | +1.00 | 1180/2540/905 | 0/8730/0 | 34.9 / 26.3 |
| 0.01 | 2643 | 13215 | 35.0% | -0.25 | 1076/2477/1072 | 57/7400/1133 | 25.9 / 22.3 |
| 0.025 | 2549 | 12745 | 35.6% | -4.01 | 834/2181/1523 | 58/5381/2768 | 20.2 / 20.1 |

The [single-map trace](single_map_trace.json) uses map 100000, planner seed 0, and Greedy decision 0 with zero-based numbering.

The [full summary](summary.json) includes resource metrics, candidate and rollout distributions, affordability across route decisions, zero-variance rates among first batches, and the mean first-batch gap and variance by rollout count.
