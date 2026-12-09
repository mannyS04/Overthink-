"""Run one Week 1 greedy mission."""
import argparse

from gridworld import SIZE
from simulation import run_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1, help="map seed (default 1)")
    seed = parser.parse_args().seed
    result = run_seed(seed)
    print(f"Greedy rover | map seed {seed} | {SIZE} x {SIZE}")
    print(f"Score {result.score} | samples {result.samples} | hazard entries {result.hazard_entries}")
    print(f"Moves {result.moves} | battery left {result.battery} | route decisions {result.decisions}")
    print(f"Observed {result.observed}/{SIZE * SIZE} cells | {result.termination}")


if __name__ == "__main__":
    main()
