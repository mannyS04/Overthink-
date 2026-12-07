# Rover belief tracker: phase 1

`belief.py` stores the rover's observations in memory. It accepts the existing
`GridEnv` observation dictionaries and does not define agent actions or read the
hidden map. The known total target count comes from the mission configuration.

```python
from belief import BeliefState
from gridworld import GridEnv, MapSpec, generate_map

spec = MapSpec(size=10, family="scattered", n_rewards=6)
env = GridEnv(generate_map(spec, seed=1))
belief = BeliefState(size=spec.size, total_targets=spec.n_rewards)
belief.update(env.reset())

print(belief.undiscovered_targets)  # 6
print(belief.unseen_probability)   # 6 / 95, about 0.0632
probabilities = belief.target_probabilities()  # a 10 x 10 list of lists
```

Feed observations in mission order, calling `belief.update(observation)` after
each one. Construct a new `BeliefState` when starting another mission, including
after resetting the world.

## Stored information

- `terrain`: observed `(row, column)` locations mapped to `free`, `wall`, or
  `hazard`. A missing entry represents unseen terrain.
- `candidates`: cells still unseen and eligible under the flat approximation.
- `discovered`: all observed target locations, including collected ones.
- `collected`: target locations collected according to positive reward events.
- `pos`, `time_left`, `score`, and `done`: the latest observed mission state.

`known_targets` returns the discovered locations that remain uncollected.
`remaining_targets` includes both known and hidden uncollected targets.

## Updating the flat belief

Each newly observed cell leaves `candidates`, regardless of its terrain or target
presence. A revealed target enters `discovered`. A positive observation-level
`reward` marks the target at `pos` as collected, even if the cumulative score is
negative. This differs from `new_cells[cell]["reward"]`, which reports original
target presence. The existing sensor retains that original presence after
collection.

The probability of an uncollected target at a cell is:

- zero for collected targets, observed empty cells, walls, or hazards;
- one for discovered, uncollected targets;
- `(total_targets - len(discovered)) / len(candidates)` for an unseen candidate.

When all targets are discovered, unseen probabilities are zero. When no
candidates remain, the unseen probability is also zero. Matrix entries sum to
`remaining_targets`, not necessarily to one. Repeated observations and replayed
collection events do not double-count targets. Contradictory observations or an
impossible configured target count are rejected without changing the belief.

## Modeling limits

This phase uses a uniform distribution over fixed-count target subsets of unseen
candidate cells. Every cell starts as a candidate; observations remove cells.
It does not learn a density or infer extra exclusions from target spacing,
starting-position rules, or map-family structure. The current map generator has
those dependencies, so this is an approximation to its true posterior.

The tracker stores unseen terrain as unknown. The separate `sampler.py` models
that terrain when creating hypothetical worlds for MCTS. Fixed target counts
make candidate cells dependent: the sampler preserves the count, rather than
flipping an independent coin at every cell. See [README.md](README.md) for the
complete autonomous comparison demo and its model assumptions.

## Checks

The tracker and tests use only the Python standard library (Python 3.10+).

```text
python -m unittest -v tests.test_belief
python -m unittest -v tests.test_gridworld
```

Tests cover flat probabilities, discovery versus collection, repeated
observations, exhausted candidates, contradictory data, and integration with
actual environment observations, including the 10 x 10 seed-1 example.
