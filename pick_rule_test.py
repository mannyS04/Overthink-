"""Old against new way of picking the final move, with free thinking.

Set before running, tried once: practice seeds 25-49 (not run before), 25 maps per
type, 50 and 200 simulations, margin 1 standard error. Keep the new rule if its
average score over both budgets is higher.
"""

import random
import statistics as st
import sys

from experiment import load, run_all, run_mission
from gridworld import FAMILIES

PATH = "results/pick_rule_test.jsonl"


def work(job):
    return run_mission(job, lambda facts: job["sims"] > 0)


def jobs():
    out = [dict(rover=f"{rule} {sims}" if sims else "greedy", family=family, seed=seed, price=0.0,
                sims=sims, planner_seed=0, margin=margin, charge_future=True)
           for family in FAMILIES for seed in range(25, 50)
           for rule, margin, sims in (("greedy", None, 0), ("old", None, 50), ("new", 1.0, 50),
                                      ("old", None, 200), ("new", 1.0, 200))]
    random.Random(0).shuffle(out)
    return out


def report():
    score = {(r["rover"], r["family"], r["seed"]): r["score"] for r in load(PATH)}
    maps = sorted({k[1:] for k in score})

    def gap(a, b, families=FAMILIES):
        d = [score[(a, *m)] - score[(b, *m)] for m in maps if m[0] in families]
        return f"{st.mean(d):+.1f} +- {1.96 * st.stdev(d) / len(d) ** 0.5:.1f}"

    for rover in ("greedy", "old 50", "new 50", "old 200", "new 200"):
        print(f"{rover:8} mean {st.mean(score[(rover, *m)] for m in maps):5.1f}  vs greedy {gap(rover, 'greedy')}  ",
              "  ".join(f"{f} {gap(rover, 'greedy', (f,))}" for f in FAMILIES))
    print("new - old at 50:", gap("new 50", "old 50"), "  at 200:", gap("new 200", "old 200"))


if __name__ == "__main__":
    if "report" not in sys.argv:
        run_all(jobs(), work, PATH)
    report()
