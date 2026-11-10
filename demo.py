"""Launch the autonomous rover demo, or run the same agents without a window."""

import argparse
import sys
from pathlib import Path

from gridworld import FAMILIES, MOVES
from simulation import ComparisonSession, DemoConfig, run_experiments


def print_summaries(rows):
    print(f"{'Agent':<12} {'Score':>7} {'Samples':>8} {'Moves':>7} {'Plan energy':>12} {'Battery':>9}")
    for row in rows:
        print(f"{row['label']:<12} {row['score']:>7.1f} {row['samples_collected']:>8} "
              f"{row['steps']:>7} {row['planning_energy']:>12.2f} {row['battery_remaining']:>9.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="complete all missions without a window")
    parser.add_argument("--experiment", action="store_true", help="run paired trials and export CSV/statistics")
    parser.add_argument("--family", choices=FAMILIES, default="scattered")
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rewards", type=int, default=6)
    parser.add_argument("--tightness", type=float, default=0.5)
    parser.add_argument("--sim-price", type=float, default=0.01)
    parser.add_argument("--budgets", type=int, nargs="+", default=[20, 50, 200])
    parser.add_argument("--sensor-radius", type=int, default=1)
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--planner-seed", type=int, default=0)
    parser.add_argument("--actions", choices=tuple(MOVES), nargs="+", default=list(MOVES),
                        help="provisional movement commands used by this demo")
    parser.add_argument("--output", type=Path, help="JSON run export, or CSV for experiments")
    parser.add_argument("--families", choices=FAMILIES, nargs="+", help="experiment families (default all)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--prices", type=float, nargs="+", default=[0.0, 0.01, 0.05])
    args = parser.parse_args(argv)

    try:
        config = DemoConfig(size=args.size, family=args.family, seed=args.seed,
                            n_rewards=args.rewards, tightness=args.tightness,
                            sim_price=args.sim_price, budgets=tuple(args.budgets),
                            sensor_radius=args.sensor_radius, max_depth=args.depth,
                            planner_seed=args.planner_seed, actions=tuple(args.actions))
        if args.experiment:
            output = args.output or Path("results/experiments.csv")
            rows, aggregates = run_experiments(config, args.families or FAMILIES,
                                               args.seeds, args.prices, output)
            print(f"Completed {len(rows)} missions across {len(aggregates)} comparison groups.")
            print(f"Saved {output} and {output.with_name(output.stem + '_summary.json')}")
        elif args.headless:
            session = ComparisonSession(config)
            print_summaries(session.run())
            output = args.output or Path(f"results/{config.family}_seed{config.seed}.json")
            session.export(output)
            print(f"Saved {output}")
        else:
            from demo_ui import launch_demo
            launch_demo(config, export_path=args.output)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
