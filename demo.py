"""Run one greedy or Monte Carlo rover mission."""
import argparse
import json
from pathlib import Path

from gridworld import SIZE
from planner import POLICIES
from simulation import run_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1, help="map seed (default 1)")
    parser.add_argument("--policy", choices=POLICIES, default="greedy")
    parser.add_argument("--planner-seed", type=int, default=0)
    parser.add_argument("--price", default="0.01")
    parser.add_argument("--threshold", default="1")
    belief = parser.add_mutually_exclusive_group()
    belief.add_argument("--flat-belief", action="store_true")
    belief.add_argument("--posterior-mean", action="store_true")
    parser.add_argument("--log", type=Path, help="write episode and decision metrics as JSON")
    args = parser.parse_args()
    settings = dict(policy=args.policy, price=args.price, planner_seed=args.planner_seed,
                    threshold=args.threshold, flat_belief=args.flat_belief, posterior_mean=args.posterior_mean)
    result = run_seed(args.seed, **settings)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(dict(map_seed=args.seed, **settings, **vars(result)),
                                       indent=2) + "\n", encoding="utf8")
    print(f"{args.policy} | map seed {args.seed} | {SIZE} x {SIZE}")
    print(f"Score {result.score} | samples {result.samples} | hazard entries {result.hazard_entries}")
    print(f"Battery: driving {result.driving_battery}, planning {result.planning_battery}, "
          f"left {result.battery} | route decisions {result.decisions}")
    print(f"Observed {result.observed}/{SIZE * SIZE} cells | {result.termination}")


if __name__ == "__main__":
    main()
