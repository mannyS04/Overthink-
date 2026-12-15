# Held-out rover evaluation

3,500 episode records from 25 maps and five planner seeds per map. Greedy shares one trajectory across all seeds and prices on each map.
Adaptive uses λ = 16. Both belief ablations use Fixed-200 at zero price and Fixed-20 at each positive price.

## Mean mission score and planning decisions

Each cell shows mean score / mean decisions that bought at least one batch.

| Price | Greedy | Fixed-20 | Fixed-60 | Fixed-200 | Adaptive | Flat belief | Posterior mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 214.48 / 0.00 | 275.44 / 16.58 | 287.73 / 16.06 | 285.25 / 16.79 | 285.39 / 16.78 | 232.93 / 22.36 | 291.68 / 16.96 |
| 0.005 | 214.48 / 0.00 | 272.26 / 16.14 | 279.86 / 14.86 | 263.70 / 13.18 | 274.48 / 15.50 | 226.32 / 19.70 | 283.81 / 15.64 |
| 0.01 | 214.48 / 0.00 | 270.77 / 15.59 | 274.30 / 13.79 | 248.90 / 10.80 | 273.39 / 15.16 | 222.66 / 19.22 | 282.35 / 15.18 |
| 0.025 | 214.48 / 0.00 | 265.20 / 14.57 | 257.28 / 11.59 | 213.28 / 7.47 | 264.26 / 14.54 | 216.66 / 17.76 | 275.07 / 14.16 |

## Paired score differences

Average the five seed differences within each map. The 95% intervals use 10,000 percentile bootstrap samples of whole maps.

| Price | Policy − comparator | Mean difference | 95% CI |
|---:|---|---:|---:|
| 0 | adaptive − fixed-200 | +0.14 | [-0.05, +0.48] |
| 0 | fixed-200 − flat-belief | +52.32 | [+26.86, +81.35] |
| 0 | fixed-200 − posterior-mean | -6.43 | [-13.73, +0.14] |
| 0.005 | adaptive − fixed-20 | +2.22 | [-10.24, +12.82] |
| 0.005 | fixed-20 − flat-belief | +45.94 | [+13.82, +78.35] |
| 0.005 | fixed-20 − posterior-mean | -11.55 | [-24.02, +1.23] |
| 0.01 | adaptive − fixed-20 | +2.62 | [-7.49, +12.91] |
| 0.01 | fixed-20 − flat-belief | +48.11 | [+15.49, +80.72] |
| 0.01 | fixed-20 − posterior-mean | -11.58 | [-24.19, +1.30] |
| 0.025 | adaptive − fixed-20 | -0.94 | [-4.85, +2.66] |
| 0.025 | fixed-20 − flat-belief | +48.54 | [+15.04, +80.93] |
| 0.025 | fixed-20 − posterior-mean | -9.87 | [-22.77, +3.36] |

## Decision-flip audit

Each qualifying Greedy decision has five replays, one per planner seed. Changes in score are the 200-rollout branch minus the 20-rollout branch.

| Price | Qualifying decisions | Replays | Flip rate | Mean score change | Flips gain/tie/loss | Unchanged gain/tie/loss | Adaptive rollouts, flip / unchanged |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 682 | 3410 | 36.2% | +0.39 | 285/707/242 | 0/2176/0 | 200.0 / 194.0 |
| 0.005 | 682 | 3410 | 36.2% | +0.38 | 273/728/233 | 0/2176/0 | 36.5 / 27.1 |
| 0.01 | 675 | 3375 | 36.6% | -0.95 | 234/713/287 | 9/1829/303 | 26.2 / 22.6 |
| 0.025 | 649 | 3245 | 37.0% | -2.56 | 195/690/316 | 9/1614/421 | 20.2 / 20.1 |

The [single-map trace](single_map_trace.json) uses map 100000, planner seed 0, and Greedy decision 0 with zero-based numbering.

The [full summary](summary.json) includes resource metrics, candidate and rollout distributions, affordability across route decisions, zero-variance rates among first batches, and the mean first-batch gap and variance by rollout count.
