# When Does Planning Pay Off?

Run a greedy or one-ply Monte Carlo rover on a freshly generated 25 × 25 map. The map seed determines the terrain and hidden features. The planner seed controls the rollouts.

## Experimental results

**[Read the 100-map results](results/week3-expanded-100/summary.md)** · [Charts](results/week3-expanded-100/plots/) · [14,000 episode records (CSV)](results/week3-expanded-100/episodes.csv) · [All results and replay logs](results/)

The rover uses one battery for planning and driving. We tested four costs per simulated trip, called a rollout, on the same 100 maps.

- **More planning helped when it was free.** Raising the cap from 20 to 200 rollouts gained 17.56 points per mission on average. At the highest cost, it lost 50.21 points.
- **Adaptive planning preserved driving range.** At the highest cost, Adaptive stopped after one batch in 98.7% of planning decisions. It beat Fixed-200 by 49.84 points and finished 0.37 points behind Fixed-20.
- **Terrain information helped at every cost.** Learning a separate sample rate for each terrain earned 50–55 more points per mission than pooling observations across terrains.

![Mean mission scores for Greedy, three fixed rollout budgets and Adaptive across four rollout costs](results/week3-expanded-100/plots/mission_score.png)

## Branches

- `main`: final version used in the report
- `demo`: first rover demo
- `table-rover`: Maanveer's think-or-act experiment
- `updated-plan`: where the final version was built

## Run a mission

On Windows, double-click `run_interactive_demo.cmd` to open the side-by-side demo. The launcher builds the rollout library if it is missing.

To launch the Tk window directly, run these commands.

```text
python build_rollout.py
python interactive_demo.py --seed 2 --planner-seed 0 --price 0.010
```

Choose a development map, planner seed, and price. Press Enter after typing a seed. Step advances each rover by one route decision or one driving move. Play advances both until you pause or both missions end. Reset restores the selected run and its initial camera readings.

Select **Held-out replay** to open the 100-map evaluation. The status line identifies the archive and marks the run as replay. Use **Archive** to switch to the original 25-map evaluation.

```powershell
.\run_interactive_demo.cmd --held-out --seed 100025 --planner-seed 0 --price 0.005
.\run_interactive_demo.cmd --held-out --archive 25
```

The first command opens Fixed-20 and Adaptive on the replay used in the presentation. Both finish at 138 points. Fixed-20 spends 97 units driving and 3.0 planning, with 0 left. Adaptive spends 94 driving and 4.7 planning, with 1.3 left.

Use **Left rover** and **Right rover** to pick policies that share a map, planner seed, and price. Switch to **All seven** for the full grid. Click a map or **Inspect** to see that rover’s latest decision and saved estimates. Changing a selection restarts playback. Replay reads `results/week3-expanded-100/` or `results/week3/` and reconstructs driving and camera observations from saved waypoints and charges. Replay runs without the rollout library.

Bright cells show each rover’s camera memory. The white outline marks its current camera footprint. The solid line shows the driven route, and the dashed line shows the remaining planned path. The decision panel holds the terrain estimates and frontier candidates from the most recent decision. Each batch row shows cumulative rollouts bought and the largest estimated value of another batch, in mission points. Only Adaptive uses the displayed threshold to stop.

Greedy uses Python 3.10 or newer and the standard library. The Monte Carlo policies and their tests also require a rollout library. Build it once with a C++17 compiler that targets the same architecture as Python. The build script uses `g++` by default and accepts a compiler path in `CXX`.

```text
python build_rollout.py
python demo.py --seed 1
python demo.py --seed 1 --policy fixed-60 --price 0.01 --planner-seed 3 --log results/episode.json
python demo.py --seed 1 --policy adaptive --price 0.01 --threshold 1 --planner-seed 3
python -m unittest discover -v
```

Use `--flat-belief` to pool safe-cell evidence into one Beta distribution. Use `--posterior-mean` to keep separate beliefs and use each terrain rate’s mean in rollouts. On Windows, `run_demo.cmd` accepts the same mission arguments. On a machine with Python installed through uv, prefix each Python command with `uv run --no-project --no-python-downloads`.

The rover starts at (12, 12) with 100 battery units. It sees all four terrain regions. Each cell except the start has a 5% chance of containing a hazard. The generator assigns safe-cell sample rates of 0.25, 0.05, 0.01, and 0.01 to the terrain types by seeded permutation.

A radius-2 Manhattan camera records original cell contents at startup and after each move. The rover earns 10 points on first entry to a sample and loses 2 on every entry to a hazard. A sample at the starting cell pays on re-entry. Each move costs one battery unit.

## Plan a route

All policies use the Week 1 A* routes to reachable sample and frontier waypoints. If a known sample is reachable, drive to the nearest one by path cost with zero simulations. Monte Carlo planning requires at least two reachable frontier candidates and no reachable known sample. Each rollout starts with one frontier candidate, then uses greedy for later decisions. It copies the public decision state, including remaining battery and collection history. It draws one terrain rate per Beta belief and samples each unseen cell when the simulated camera first reaches it. Its return counts new mission points over at most 20 driving moves.

A batch contains 20 rollouts. Fixed-20, Fixed-60, Fixed-200, and adaptive stopping share the same first-batch allocation and value-of-information calculation. Each batch must leave one real move available. All rollouts at a decision start with the battery observed at that decision. The real rover pays for completed rollouts before driving its selected route.

The episode JSON includes the score, sample count, hazard entries, battery ledger, observed cell count and fraction, route decisions, and stop reason. Each entry in `decision_log` records the position, selected waypoint, candidate count, battery before planning, 20- and 200-rollout affordability, and simulations bought. After a first batch, the log includes the top-two mean gap, each candidate's visits, mean and sample variance, and an all-zero-variance flag. Decisions without a first batch store null for those measurements.

## Repeat the development calibration

```text
python build_rollout.py
python calibrate.py --workers 6
```

The calibration pairs map seeds 0–14 with planner seeds 0–4. It runs greedy and all three fixed budgets at each price. It sweeps λ values 0.25, 0.5, 1, 2, 4, 8, 16, and 32 at each positive price. At zero price, one adaptive run per seed pair supplies the common result for all thresholds. Each configuration includes 75 episodes. A tie in mean score selects the smaller threshold or budget.

The calibration writes one compressed JSON Lines episode log per seed pair under `results/development/`. It resumes complete seed pairs for the same source and library fingerprint. The development summary records the log directory, scores, mean decisions per episode that bought a batch, and zero-variance counts. Week 3 can read the selected threshold and fixed budgets directly from the frozen settings.

- [Frozen settings](calibration/frozen_settings.json)
- [Development summary](calibration/development_summary.json)
- [Revised experiment plan](revised_experiment_plan.md)

## Run the held-out evaluation

```text
python build_rollout.py
python -m unittest discover -v
python evaluate.py --workers 12
python plot_evaluation.py
```

For the expanded evaluation, run `python evaluate.py --map-set expanded --workers 12`, then run `python plot_evaluation.py results/week3-expanded-100/summary.json`. It uses map seeds 100000–100099 and reports a replication estimate for the 75 fresh maps (100025–100099). The evaluator checks for seed overlap and compares the rerun of the original 25 maps with the archived Week 3 records.

The plotting command needs Matplotlib. With uv, run it with `uv run --no-project --no-python-downloads --with matplotlib==3.11.2 python -B plot_evaluation.py`.

The evaluation reads the frozen settings and pairs map seeds 100000–100024 with planner seeds 0–4. It reuses one Greedy trajectory per map and records affordability at each price. The full Bayesian and ablation runs share the same seed schedule at the start of each episode. Posterior-mean rollouts use the terrain Beta means and skip the Beta draws. The hidden-cell sampling rules are the same for all belief modes.

The audit replays each qualifying Greedy decision with each of the five planner seeds. It checks Fixed-20 and Adaptive against the waypoint assignments, seeds, and returns recorded in the Fixed-200 sequence. Each replay branch pays its planning cost, drives the selected route, and resumes with Greedy.

The evaluator writes `summary.md`, `summary.json`, the episode and paired-comparison CSVs, `decision_flips.csv`, and `single_map_trace.json` to `results/week3/`. The summary points to compressed per-map records that include the full decision logs and saved Greedy states. The plotting command writes PDF, SVG, and PNG figures under `results/week3/plots/`.

The earlier interactive simulator is on the `demo` branch.
