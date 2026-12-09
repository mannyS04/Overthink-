"""Run the frozen Week 3 experiment on 25 held-out maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform

from build_rollout import LIBRARY, ROOT
from decision_audit import audit_decision, check_ledger, frontier_decision
from evaluation_report import export_results
from gridworld import generate_map
from planner import BATCH, CAP, Planner
from rollout import HORIZON
from simulation import Mission, run_seed

HELD_OUT = tuple(range(100_000, 100_025))
PRICES = ("0", "0.005", "0.01", "0.025")
MAIN = ("greedy", "fixed-20", "fixed-60", "fixed-200", "adaptive")
ABLATIONS = ("flat-belief", "posterior-mean")


def load_settings():
    path = ROOT / "calibration" / "frozen_settings.json"
    frozen = json.loads(path.read_text(encoding="utf8"))
    expected = {"0": 200, "0.005": 20, "0.01": 20, "0.025": 20}
    if (frozen["adaptive_lambda"] != 16 or frozen["fixed_budget_by_price"] != expected
            or frozen["planner_seeds"] != list(range(5))
            or (frozen["horizon"], frozen["batch_size"], frozen["cap"]) != (HORIZON, BATCH, CAP)):
        raise ValueError("Week 2 settings differ from the frozen evaluation protocol")
    if set(HELD_OUT) & set(frozen["development_map_seeds"]):
        raise ValueError("Development and held-out seeds overlap")
    return frozen


def verify_episode(result, price):
    check_ledger(result)
    bought = 0
    for decision in result.decision_log:
        battery = Decimal(str(decision["battery_before"]))
        n = decision["simulations_bought"]
        bought += n
        if n not in range(0, CAP + 1, BATCH) or battery - n*price < 1:
            raise ValueError("An episode exceeded its planning budget or failed to reserve one move")
        if (decision["affordable_20"] != (battery >= 1 + BATCH*price)
                or decision["affordable_200"] != (battery >= 1 + CAP*price)):
            raise ValueError("Episode affordability flags disagree with its battery")
        if n and (not 2 <= decision["candidate_count"] <= 4
                  or sum(s["visits"] for s in decision["final_estimates"]) != n):
            raise ValueError("Episode has an invalid planning decision")
    if bought*price != Decimal(str(result.planning_battery)):
        raise ValueError("Episode planning charge differs from the rollout count")


def greedy_log(result, price):
    # The trajectory is deterministic. Only the affordability flags vary by price.
    return [dict(row, affordable_20=Decimal(str(row["battery_before"])) >= 1 + BATCH*price,
                 affordable_200=Decimal(str(row["battery_before"])) >= 1 + CAP*price)
            for row in result.decision_log]


def run_map(output, map_seed, frozen):
    path = output / f"map-{map_seed}.json.gz"
    if path.is_file():
        return path
    snapshots = []

    def save_decision(mission, choices, decision):
        if frontier_decision(choices):
            snapshots.append((mission.fork(Planner()), choices, decision))

    greedy = Mission(generate_map(map_seed)).run(on_decision=save_decision)
    verify_episode(greedy, Decimal(0))
    episodes = []
    audit = []
    example = None
    fallback = None
    threshold = frozen["adaptive_lambda"]
    seeds = frozen["planner_seeds"]
    for label in PRICES:
        price = Decimal(label)
        fixed = f'fixed-{frozen["fixed_budget_by_price"][label]}'
        greedy_record = dict(vars(greedy), decision_log=greedy_log(greedy, price))
        for seed in seeds:
            pair = dict(map_seed=map_seed, planner_seed=seed, price=label)
            episodes.append(dict(**pair, policy="greedy", **greedy_record))
            for policy in MAIN[1:] + ABLATIONS:
                active = fixed if policy in ABLATIONS else policy
                result = run_seed(map_seed, policy=active, planner_seed=seed, price=label,
                                  threshold=threshold, flat_belief=policy == "flat-belief",
                                  posterior_mean=policy == "posterior-mean")
                verify_episode(result, price)
                episodes.append(dict(**pair, policy=policy, **vars(result)))

    for snapshot, choices, decision in snapshots:
        for seed in seeds:
            rows, _ = audit_decision(snapshot, choices, decision, map_seed, seed, PRICES, threshold)
            audit.extend(rows)
            if example is None and (fallback is None or any(row["flipped"] for row in rows)):
                _, trace = audit_decision(snapshot, choices, decision, map_seed, seed, PRICES,
                                          threshold, trace=True)
                if any(row["flipped"] for row in rows):
                    example = trace
                elif fallback is None:
                    fallback = trace
    states = [dict(decision=decision, position=snapshot.position, battery=float(snapshot.battery),
                   driving_battery=snapshot.moves, hazard_entries=snapshot.hazard_entries,
                   collected=sorted(snapshot.collected),
                   observed=[[cell, feature.value] for cell, feature in sorted(snapshot.belief.observed.items())],
                   belief={kind.value: vars(rate) for kind, rate in snapshot.belief.rates.items()},
                   choices=[dict(cell=w.cell, path=w.route.path, cost=w.route.cost) for w in choices])
              for snapshot, choices, decision in snapshots]
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf8", compresslevel=1) as stream:
        json.dump(dict(map_seed=map_seed, episodes=episodes, audit=audit, states=states,
                       trace=example or fallback), stream, separators=(",", ":"))
    temporary.replace(path)
    return path


def provenance(frozen):
    sources = ("evaluate.py", "evaluation_report.py", "decision_audit.py", "gridworld.py", "belief.py",
               "navigation.py", "simulation.py", "planner.py", "rollout.py", "rollout.cpp")
    details = dict(map_seeds=HELD_OUT, frozen=frozen, prices=PRICES, python=platform.python_version(),
                   source_hashes={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                   library_hash=sha256(LIBRARY.read_bytes()).hexdigest())
    run_id = sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()[:16]
    return run_id, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "week3")
    args = parser.parse_args()
    frozen = load_settings()
    run_id, details = provenance(frozen)
    output = args.output.resolve()
    blocks = output / "runs" / run_id
    blocks.mkdir(parents=True, exist_ok=True)
    print(f"Held-out run {run_id} | {len(HELD_OUT)} maps | {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_map, blocks, seed, frozen) for seed in HELD_OUT]
        paths = []
        for done, job in enumerate(as_completed(jobs), 1):
            paths.append(job.result())
            print(f"Completed {done}/{len(jobs)} maps", flush=True)
    export_results(output, sorted(paths), details=dict(details, run_id=run_id, workers=args.workers,
                                                        block_directory=blocks.relative_to(output).as_posix()),
                   policies=MAIN + ABLATIONS)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
