# When Does Planning Pay Off?

An autonomous rover comparison: collect science targets while movement and MCTS
planning draw from the same simulated battery. The local demo runs greedy and
three MCTS budgets on identical hidden maps and starting observations.

## Run the demo

On Windows, double-click **run_demo.cmd**. It uses an existing Python interpreter
through `uv`, `py`, or `python`, without downloading packages. On this machine,
`uv` locates the already installed Python 3.12 interpreter.

Alternatively, with Python 3.10+ and Tkinter:

```text
python demo.py
```

All new demo code uses the standard library. The original static `render.py`
additionally requires Matplotlib; it is not imported by the animated demo.

The default comparison uses the existing top-left 10 x 10 seed-1 example:
`scattered`, six known targets, 44 initial battery units, radius-one sensing,
10 points per target, a 2-point penalty per hazard entry, and planning price
0.01 per simulation. Greedy has no planning-energy charge. MCTS budgets are
20, 50, and 200 simulations per real decision, capped near battery exhaustion.

The run starts automatically. Pause, Step, Restart / Apply, and playback speed
control the display; policies choose all navigation actions. Change map family,
seed, or planning price and select Restart / Apply for another matched run.
The heatmap toggle shows per-cell target probabilities. The hypothetical-path
toggle overlays a few paths actually simulated by MCTS.

Search statistics are an animation of snapshots captured during completed
searches. They are explicitly labeled as replay. The real rover remains at its
previous position during this animation, then its chosen action is displayed.
Playback speed and UI rendering do not change the simulation count or energy.

The HUD shows score, collected/discovered targets, movement steps, remaining
battery, split driving/planning energy, and root action visits/expected future
points. These action values estimate additional reward within the planning
horizon. Export JSON saves actual trajectories, beliefs, statistics, and results.

## Autonomous runs without a window

```text
python demo.py --headless
python demo.py --headless --family guarded --seed 2 --sim-price 0.001
python demo.py --headless --sim-price 0 --budgets 20 50 200
```

If `python` is not on PATH, prefix commands with
`uv run --no-project --no-python-downloads`, or pass arguments to `run_demo.cmd`:

```text
run_demo.cmd --headless --output results/my_run.json
```

Other parameters include `--depth`, `--tightness`, `--sensor-radius`,
`--planner-seed`, `--rewards`, and `--size`. Use `python demo.py --help` for all
options. The window is designed for greedy plus up to three MCTS budgets.

## Paired experiments

```text
python demo.py --experiment --families scattered guarded --seeds 0 1 2 --prices 0 0.01 0.05 --output results/development.csv
```

Every combination uses one shared map and initial battery for all agents. The
CSV records individual scores, samples, hazards, steps, simulations, energy,
termination, and paired score gain versus greedy. An adjacent `_summary.json`
reports means and sample standard deviations across map seeds. Map RNG and
planner RNG are separate; fixed configurations reproduce decisions and routes.
Wall-clock planning timings can vary between runs.

Seeds 0--999 are development maps. Keep the generator's test seeds
100000--100199 separate for final evaluation, for example:

```text
python demo.py --experiment --families scattered rooms guarded decoy --seeds 100000 100001 100002 --prices 0 0.001 0.01 --output results/test_trials.csv
```

Saved validation runs use development seeds, not held-out test results. A single
demo map does not establish a general planning advantage. Higher simulation
budgets can improve route choices, waste energy, or worsen finite-budget search.

## How the implementation fits together

- `belief.py`: observation memory and flat, fixed-count target beliefs. See
  [BELIEF.md](BELIEF.md) for the update rules and public queries.
- `sampler.py`: complete hypothetical continuations consistent with observed
  facts and the remaining target count.
- `navigation.py`: a known-terrain nearest-target/frontier greedy baseline.
- `mcts.py`: an action/observation-history MCTS tree with observation-only greedy
  rollouts, root search statistics, and hypothetical paths.
- `simulation.py`: the shared autonomous mission loop, energy ledger, paired
  comparisons, and exports.
- `demo.py` and `demo_ui.py`: command-line entry point and responsive Tk window.

Only the mission controller owns the real environment. Planners receive the
rover's belief, never the actual hidden map. Hypothetical simulators own their
own sampled maps. Tree and rollout decisions use observations available in
their simulated history. The original map and targets appear in JSON exports
for analysis, outside the policy interface.

The simulator's existing N/S/E/W commands are the provisional action adapter for
this demo. They remain configurable with `--actions`; the belief and planner
interfaces do not establish the team's final research action definition.

## Energy and model assumptions

Each attempted real move costs one unit, including a blocked move. Each completed
root MCTS simulation costs `sim_price`, regardless of the number of hypothetical
moves in that simulation. Hypothetical driving and future planning spend only
hypothetical battery. Search budgets reserve one real move and fall back to the
same deterministic greedy policy when no simulations are affordable. Greedy and
zero-budget MCTS therefore have identical trajectories.

Real battery accounting is `initial = driving + planning + remaining`, up to
floating-point tolerance. A fractional remainder below one ends the mission and
stays visible as remaining battery. Score is `10 * samples - 2 * hazard_entries`;
planning energy affects available actions rather than being subtracted from
score again. Energy units and per-simulation price are research-model parameters,
not measurements of the computer's electrical power.

Targets are drawn uniformly without replacement from unseen candidates, so the
known target count is exact. Sampled target locations are free; observed terrain
is fixed. Other unseen terrain uses constant wall/hazard probabilities derived
from the configured map family/default densities. This is a deliberate flat
approximation: generator target-spacing rules, structured rooms/rings, and
global reachability constraints are not inferred. Unseen sampled targets can be
unreachable, unlike generated real maps.

MCTS uses undiscounted future sample reward minus hazard penalties, cuts off at
the configured depth (default 20 actions) or energy exhaustion, and budgets the
same planning effort at future simulated decisions. It rebuilds its search after
each real observation. This is a finite-budget POMCP-style implementation,
inspired by [Silver and Veness](https://papers.neurips.cc/paper_files/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf),
with an approximate belief/world model and no claim of optimality.

## Verification

```text
python -m unittest discover -v
python test_gridworld.py
```

The tests cover belief updates, count-preserving sampling, observation-only
navigation and search, planning/movement energy, zero/free/expensive planning,
determinism, paired exports, and UI lifecycle behavior. UI tests require a desktop
with Tk. Algorithm and mission tests can be run separately without a window.
Generated results are stored under `results/` and ignored by Git.
