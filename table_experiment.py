"""Build the think-or-act table, then test it on unseen maps.

  python3 table_experiment.py check    small check with timing
  python3 table_experiment.py collect  night 1: random tables on practice maps
  python3 table_experiment.py build    make the table from night 1
  python3 table_experiment.py test     the finished table on the test maps (test 1: a second planner seed)
  python3 table_experiment.py report   results of the test

Night 1: every mission gets a random table, which says think (MCTS 200) or act
(greedy) for each of the 9 situations, and follows it for the whole mission. The
same map is also run with the exact opposite table. Comparing the two shows what
thinking in each situation is worth. Both commands can be stopped and restarted.
"""

import json
import math
import random
import statistics as st
import sys
from pathlib import Path

from experiment import load, run_all, run_mission
from gridworld import FAMILIES, PRACTICE_SEEDS, TEST_SEEDS

BATTERY = ("high", "medium", "low")
SEES = ("target", "trap", "nothing")
BOXES = [f"{battery}/{sees}" for battery in BATTERY for sees in SEES]
PRICES = (0.001, 0.003, 0.01)
SIMS = 200
MARGIN = 1.0
COLLECT, TABLE, TEST, CHECK = (f"results/{name}" for name in (
    "collect.jsonl", "table.json", "test.jsonl", "check.jsonl"))


def box(facts):
    sees = "target" if facts["target"] else "trap" if facts["trap"] else "nothing"
    return f"{facts['battery']}/{sees}"


def work(job):
    """job['table'] is a string of 0/1, one per box, or a rate for random thinking."""
    if isinstance(job["table"], str):
        table = dict(zip(BOXES, job["table"]))
        think = lambda facts: table[box(facts)] == "1"
    else:
        rng = random.Random(f"{job['family']} {job['seed']} {job['price']} {job['planner_seed']}")
        think = lambda facts: rng.random() < job["table"]
    row = run_mission(job, think)
    row["log"] = [[BOXES.index(box(s)), s["time_left"], s["sims"], s["greedy"], s["action"], s["top"]]
                  for s in row["log"]]
    return {key: value for key, value in row.items() if key not in job}


def mission(rover, family, seed, price, table, planner_seed=0):
    # Only the rover that thinks at every step imagines paying at every later step.
    return dict(rover=rover, family=family, seed=seed, price=price, table=table, sims=SIMS,
                planner_seed=planner_seed, margin=MARGIN, charge_future=rover == "always")


def collect_jobs(seeds):
    out = []
    for seed in seeds:
        batch = []
        for family in FAMILIES:
            for price in PRICES:
                rng = random.Random(f"table {family} {seed} {price}")
                table = "".join(rng.choice("01") for _ in BOXES)
                batch += [mission("random", family, seed, price, table),
                          mission("random", family, seed, price, table.translate({48: 49, 49: 48}))]
        out += batch                    # whole seeds in order, so stopping early is fine
    return out


def solve(a, b):
    n = len(b)
    m = [row[:] + [float(i == j) for j in range(n)] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        m[i] = [v / m[i][i] for v in m[i]]
        for r in range(n):
            if r != i:
                m[r] = [v - m[r][i] * w for v, w in zip(m[r], m[i])]
    return [row[-1] for row in m], [m[i][n + i] for i in range(n)]


def effects(rows):
    """Points gained per mission by thinking in each box, with standard errors."""
    pairs = {}
    for row in rows:
        pairs.setdefault((row["job"]["family"], row["job"]["seed"]), []).append(row)
    data = [([1 if t == "1" else -1 for t in a["job"]["table"]], a["score"] - b["score"])
            for a, b in (pair for pair in pairs.values() if len(pair) == 2)]
    n = range(len(BOXES))
    beta, inverse = solve([[float(sum(x[i] * x[j] for x, _ in data)) for j in n] for i in n],
                          [float(sum(x[i] * y for x, y in data)) for i in n])
    noise = sum((y - sum(v * w for v, w in zip(x, beta))) ** 2 for x, y in data) / (len(data) - len(BOXES))
    return len(data), beta, [math.sqrt(noise * v) for v in inverse]


def build(path=COLLECT):
    rows, tables = load(path), {}
    for price in PRICES:
        n, beta, error = effects([r for r in rows if r["job"]["price"] == price])
        tables[str(price)] = "".join("1" if b > 0 else "0" for b in beta)
        print(f"\nprice {price}: {n} map pairs. Points per mission from thinking in each situation")
        for name, b, e in zip(BOXES, beta, error):
            sure = "" if abs(b) > 1.96 * e else "  (could be noise)"
            print(f"  {name:15} {b:+5.2f} +- {1.96 * e:.2f}  {'THINK' if b > 0 else 'act'}{sure}")
    return rows, tables


def save_table():
    rows, tables = build()
    if len(rows) < len(collect_jobs(PRACTICE_SEEDS)):
        raise SystemExit("night 1 is not finished, so no table was saved")
    Path(TABLE).write_text(json.dumps(tables, indent=2))


def run_test(planner_seed=0):
    tables = json.loads(Path(TABLE).read_text())
    maps = [(f, s) for s in TEST_SEEDS for f in FAMILIES]
    run_all([mission(rover, f, s, price, table, planner_seed) for f, s in maps for price in PRICES
             for rover, table in (("greedy", "0" * 9), ("always", "1" * 9), ("table", tables[str(price)]))],
            work, TEST)
    # Shuffle test: think as often as the table rover did, but at random moments.
    for_rate = [r for r in load(TEST) if r["job"]["rover"] == "table"
                and r["job"]["planner_seed"] == planner_seed]
    jobs = []
    for price in PRICES:
        steps = [s for r in for_rate if r["job"]["price"] == price for s in r["log"]]
        rate = round(sum(s[2] > 0 for s in steps) / len(steps), 4)
        jobs += [mission("shuffled", f, s, price, float(rate), planner_seed) for f, s in maps]
    run_all(jobs, work, TEST)


def report(path=TEST):
    rows = load(path)
    for price in PRICES:
        runs = {}                       # average the planner seeds on each map first
        for r in rows:
            if r["job"]["price"] == price:
                runs.setdefault((r["job"]["rover"], r["job"]["family"], r["job"]["seed"]), []).append(r["score"])
        score = {key: st.mean(values) for key, values in runs.items()}
        print(f"\nprice {price}")
        for rover in ("greedy", "always", "table", "shuffled"):
            line = []
            for families in (FAMILIES, *((f,) for f in FAMILIES)):
                d = [v - score["greedy", k[1], k[2]] for k, v in score.items() if k[0] == rover and k[1] in families]
                if len(d) > 1:
                    line.append(f"{st.mean(d):+.1f} +- {1.96 * st.stdev(d) / len(d) ** .5:.1f}")
            own = [v for k, v in score.items() if k[0] == rover]
            if own:
                print(f"  {rover:9} mean {st.mean(own):5.1f}   vs greedy: all", "  ".join(
                    f"{name} {text}" for name, text in zip(("", *FAMILIES), line)))


def check():
    jobs = collect_jobs(range(50, 55)) + [
        mission(rover, f, s, price, table) for s in range(50, 55) for f in FAMILIES for price in PRICES
        for rover, table in (("greedy", "0" * 9), ("always", "1" * 9))]
    run_all(jobs, work, CHECK)
    rows = load(CHECK)
    for rover in ("greedy", "always", "random"):
        for price in PRICES:
            t = [r for r in rows if (r["job"]["rover"], r["job"]["price"]) == (rover, price)]
            print(f"{rover:7} {price}: {len(t)} missions, {st.mean(r['seconds'] for r in t):5.1f} s each, "
                  f"battery driving {st.mean(r['movement_energy'] for r in t):.1f}, "
                  f"thinking {st.mean(r['planning_energy'] for r in t):.1f}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "collect":
        run_all(collect_jobs(PRACTICE_SEEDS), work, COLLECT)
    elif command == "test":
        run_test(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        {"check": check, "build": save_table, "report": report}[command]()
