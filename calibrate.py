"""Tune on the 15 development seeds. Each worker runs one paired map/seed block."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys

from build_rollout import LIBRARY, ROOT
from planner import BATCH, CAP
from rollout import HORIZON
from simulation import run_seed

MAPS = range(15)
SEEDS = range(5)
PRICES = ("0", "0.005", "0.01", "0.025")
THRESHOLDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
BUDGETS = (20, 60, 200)


def configurations():
    for price in PRICES:
        yield "greedy", price, None
        for cap in BUDGETS:
            yield f"fixed-{cap}", price, None
        for threshold in THRESHOLDS if price != "0" else (1.0,):
            yield "adaptive", price, threshold


def run_block(directory, map_seed, planner_seed):
    name = f"map-{map_seed:02d}-seed-{planner_seed}"
    small = directory / (name + ".json")
    raw = directory / (name + ".jsonl.gz")
    if small.exists() and raw.exists():
        return json.loads(small.read_text())
    summaries = []
    with gzip.open(raw.with_suffix(".tmp"), "wt", encoding="utf8", compresslevel=1) as out:
        for policy, price, threshold in configurations():
            settings = dict(policy=policy, map_seed=map_seed, planner_seed=planner_seed,
                            threshold=threshold, price=price, flat_belief=False)
            result = run_seed(map_seed, policy=policy, price=price, planner_seed=planner_seed,
                              threshold=threshold or 1.0)
            episode = dict(**settings, **vars(result))
            out.write(json.dumps(episode, separators=(",", ":")) + "\n")
            first = [r for r in result.decision_log if r["first_batch"] is not None]
            zero = [r for r in first if r["first_batch_all_zero_variance"]]
            summaries.append(dict(**settings, score=result.score, decisions=result.decisions,
                                  first_batches=len(first), zero_first_batches=len(zero),
                                  zero_stopped_at_20=sum(r["simulations_bought"] == BATCH for r in zero),
                                  simulations=sum(r["simulations_bought"] for r in first)))
    raw.with_suffix(".tmp").replace(raw)
    small.with_suffix(".tmp").write_text(json.dumps(summaries), encoding="utf8")
    small.with_suffix(".tmp").replace(small)
    return summaries


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"], row["price"], row["threshold"]].append(row)
    metrics = []
    scores = {}
    for key in configurations():
        group = groups[key]
        if {(r["map_seed"], r["planner_seed"]) for r in group} != {
                (m, s) for m in MAPS for s in SEEDS} or len(group) != len(MAPS) * len(SEEDS):
            raise ValueError(f"Incomplete development comparison for {key}")
        policy, price, threshold = key
        score = sum(r["score"] for r in group)
        scores[key] = score
        counts = {k: sum(r[k] for r in group) for k in
                  ("decisions", "first_batches", "zero_first_batches", "zero_stopped_at_20",
                   "simulations")}
        metrics.append(dict(policy=policy, price=price, threshold=threshold, episodes=len(group),
                            mean_score=score/len(group),
                            mean_planning_decisions_per_episode=counts["first_batches"]/len(group),
                            **counts))
    totals = {v: sum(scores["adaptive", p, v] for p in PRICES[1:]) for v in THRESHOLDS}
    best = max(THRESHOLDS, key=totals.get)
    fixed = {p: max(BUDGETS, key=lambda b: scores[f"fixed-{b}", p, None]) for p in PRICES}
    selected = [m for m in metrics if m["policy"] == "adaptive" and
                (m["price"] == "0" or m["threshold"] == best)]
    first = sum(m["first_batches"] for m in selected)
    stopped = sum(m["zero_stopped_at_20"] for m in selected)
    return (dict(adaptive_lambda=best, fixed_budget_by_price=fixed, horizon=HORIZON,
                 batch_size=BATCH, cap=CAP, development_map_seeds=list(MAPS), planner_seeds=list(SEEDS)),
            dict(episodes=len(rows), metrics=metrics,
                 positive_price_lambda_means={v: t/(3*len(MAPS)*len(SEEDS)) for v, t in totals.items()},
                 selected_adaptive_zero_variance_stops=dict(count=stopped, first_batches=first,
                                                           rate=stopped/first)))


def fingerprint():
    digest = hashlib.sha256()
    for name in ("calibrate.py", "planner.py", "simulation.py", "navigation.py", "rollout.py",
                 "belief.py", "gridworld.py", "rollout.cpp"):
        digest.update((ROOT / name).read_bytes())
    digest.update(LIBRARY.read_bytes())
    digest.update(sys.version.encode())
    return digest.hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_id = fingerprint()
    directory = ROOT / "results" / "development" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_block, directory, m, s) for m in MAPS for s in SEEDS]
        for done, job in enumerate(as_completed(jobs), 1):
            rows.extend(job.result())
            print(f"Development map/seed blocks {done}/{len(jobs)}", flush=True)
    settings, summary = summarize(rows)
    summary.update(raw_logs=str(directory.relative_to(ROOT).as_posix()), workers=args.workers,
                   python=platform.python_version(), library_sha256=hashlib.sha256(LIBRARY.read_bytes()).hexdigest())
    output = ROOT / "calibration"
    output.mkdir(exist_ok=True)
    for name, data in (("development_summary", summary), ("frozen_settings", settings)):
        path = output / (name + ".json")
        path.with_suffix(".tmp").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
        path.with_suffix(".tmp").replace(path)
    print(json.dumps(settings), flush=True)
    print(json.dumps(summary["selected_adaptive_zero_variance_stops"]), flush=True)


if __name__ == "__main__":
    main()
