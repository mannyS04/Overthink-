# When Does Planning Pay Off?

Run a greedy rover on a freshly generated 25 × 25 map. Each run takes one integer seed. The same seed reproduces the terrain, hidden features, and greedy route. The simulator uses Python 3.10 or newer and the standard library.

```text
python demo.py --seed 1
python -m unittest discover -v
```

On Windows, run `run_demo.cmd --seed 1`. The launcher uses an installed Python through `uv`, `py`, or `python`. To run the tests through `uv`, use `uv run --no-project --no-python-downloads python -m unittest discover -v`.

The rover starts at (12, 12) with 100 battery units. It can see all four terrain regions. Each cell except the start has a 5% chance of containing a hazard. Safe cells can contain samples. The generator assigns sample rates of 0.35, 0.15, 0.02, and 0.02 to the terrain types by seeded permutation.

A radius-2 Manhattan camera records original cell contents at startup and after each move. The rover earns 10 points on first entry to a sample and loses 2 on every entry to a hazard. A sample at the starting cell pays on re-entry. Each move costs one battery unit.

Greedy navigation uses A* to route to known samples and frontier cells. It favors sample waypoints and breaks cost ties by row, then column. The mission summary reports the score, sample count, hazard entries, moves, remaining battery, route decisions, observed cells, and stop reason.

See the [revised experiment plan](revised_experiment_plan.md) for the Week 1 rules. The earlier interactive simulator is on the `demo` branch.
