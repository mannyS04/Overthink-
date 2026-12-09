"""Run the frozen rover experiment on the initial or expanded held-out set."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
import re

from build_rollout import LIBRARY, ROOT
from decision_audit import audit_decision, check_ledger, frontier_decision
from evaluation_report import export_results
from gridworld import generate_map
from planner import BATCH, CAP, Planner
from rollout import HORIZON
from simulation import Mission, run_seed

HELD_OUT = tuple(range(100_000, 100_025))
EXPANDED = tuple(range(100_000, 100_100))
FRESH = EXPANDED[len(HELD_OUT):]
RESULTS = ROOT / "results"
INITIAL_OUTPUT = RESULTS / "week3"
EXPANDED_OUTPUT = RESULTS / "week3-expanded-100"
PRICES = ("0", "0.005", "0.01", "0.025")
MAIN = ("greedy", "fixed-20", "fixed-60", "fixed-200", "adaptive")
ABLATIONS = ("flat-belief", "posterior-mean")


def load_settings(maps=HELD_OUT):
    path = ROOT / "calibration" / "frozen_settings.json"
    frozen = json.loads(path.read_text(encoding="utf8"))
    expected = {"0": 200, "0.005": 20, "0.01": 20, "0.025": 20}
    if (frozen["adaptive_lambda"] != 16 or frozen["fixed_budget_by_price"] != expected
            or frozen["planner_seeds"] != list(range(5))
            or (frozen["horizon"], frozen["batch_size"], frozen["cap"]) != (HORIZON, BATCH, CAP)):
        raise ValueError("Week 2 settings differ from the frozen evaluation protocol")
    if set(maps) & set(frozen["development_map_seeds"]):
        raise ValueError("Development and held-out seeds overlap")
    return frozen


def prior_map_seeds(results, output):
    """Read seed identifiers from archived manifests, episode tables and block names."""
    seeds = set()
    for path in results.rglob("*"):
        if not path.is_file() or path.is_relative_to(output):
            continue
        block = re.fullmatch(r"map-(\d+)(?:-seed-\d+)?\.json(?:l)?(?:\.gz)?", path.name)
        if block:
            seeds.add(int(block[1]))
        elif path.suffix == ".json":
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(record, dict):
                for name in ("map_seeds", "development_map_seeds"):
                    seeds.update(record.get(name, []))
                if "map_seed" in record:
                    seeds.add(record["map_seed"])
        elif path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as stream:
                rows = csv.DictReader(stream)
                if "map_seed" in (rows.fieldnames or ()):
                    seeds.update(int(row["map_seed"]) for row in rows)
    return seeds


def prepare_expanded_output(output, run_id, *, results=RESULTS):
    if output != results.resolve() / EXPANDED_OUTPUT.name:
        raise ValueError(f"Expanded evaluation must write to {results / EXPANDED_OUTPUT.name}")
    overlap = set(FRESH) & prior_map_seeds(results.resolve(), output)
    if overlap:
        raise ValueError(f"Fresh held-out map seeds already appear in prior results: {sorted(overlap)}")
    marker = output / "run_manifest.json"
    if output.exists() and any(output.iterdir()):
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf8")) != {
                "run_id": run_id, "map_seeds": list(EXPANDED)}:
            raise ValueError("Expanded output already contains a different run")
    else:
        output.mkdir(parents=True, exist_ok=True)
        with marker.open("x", encoding="utf8") as stream:
            json.dump(dict(run_id=run_id, map_seeds=EXPANDED), stream)


def compare_initial_run(blocks, archive=INITIAL_OUTPUT):
    manifest = json.loads((archive / "summary.json").read_text(encoding="utf8"))
    old_blocks = archive / manifest["block_directory"]
    if tuple(manifest["map_seeds"]) != HELD_OUT:
        raise ValueError("Initial archive does not contain the expected 25 held-out seeds")
    mismatches = []
    for seed in HELD_OUT:
        name = f"map-{seed}.json.gz"
        with gzip.open(old_blocks / name, "rt", encoding="utf8") as old:
            with gzip.open(blocks / name, "rt", encoding="utf8") as new:
                if json.load(old) != json.load(new):
                    mismatches.append(seed)
    return dict(maps_compared=len(HELD_OUT), mismatched_map_seeds=mismatches,
                archive_run_id=manifest["run_id"])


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


def provenance(frozen, maps=HELD_OUT):
    sources = ("evaluate.py", "evaluation_report.py", "decision_audit.py", "gridworld.py", "belief.py",
               "navigation.py", "simulation.py", "planner.py", "rollout.py", "rollout.cpp")
    details = dict(map_seeds=maps, frozen=frozen, prices=PRICES, python=platform.python_version(),
                   source_hashes={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                   library_hash=sha256(LIBRARY.read_bytes()).hexdigest())
    run_id = sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()[:16]
    return run_id, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--map-set", choices=("initial", "expanded"), default="initial")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    expanded = args.map_set == "expanded"
    maps = EXPANDED if expanded else HELD_OUT
    frozen = load_settings(maps)
    run_id, details = provenance(frozen, maps)
    output = (args.output or (EXPANDED_OUTPUT if expanded else INITIAL_OUTPUT)).resolve()
    if expanded:
        prepare_expanded_output(output, run_id)
        details["fresh_map_seeds"] = FRESH
    else:
        protected = EXPANDED_OUTPUT.resolve()
        if output.is_relative_to(protected):
            raise ValueError("Initial evaluation cannot write to the expanded output folder")
    blocks = output / "runs" / run_id
    blocks.mkdir(parents=True, exist_ok=True)
    print(f"Held-out run {run_id} | {len(maps)} maps | {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_map, blocks, seed, frozen) for seed in maps]
        paths = []
        for done, job in enumerate(as_completed(jobs), 1):
            paths.append(job.result())
            print(f"Completed {done}/{len(jobs)} maps", flush=True)
    if expanded:
        details["initial_archive_comparison"] = compare_initial_run(blocks)
        if details["initial_archive_comparison"]["mismatched_map_seeds"]:
            raise ValueError(f"Rerun differs from initial archive: {details['initial_archive_comparison']}")
    export_results(output, sorted(paths), details=dict(details, run_id=run_id, workers=args.workers,
                                                        block_directory=blocks.relative_to(output).as_posix()),
                   policies=MAIN + ABLATIONS)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
