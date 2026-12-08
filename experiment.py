"""Overnight experiments for the table rover.

Every rover here uses Zhen's mission loop (simulation.Episode) unchanged. At each
step a rover either takes greedy's move for free, or pays for MCTS simulations.
Each finished mission is written to disk at once, so a stopped run can be started
again with the same command and will skip what is already done.
"""

import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

from gridworld import MOVES, MapSpec, generate_map
from mcts import Decision, MCTSPlanner
from navigation import greedy_action
from simulation import DemoConfig, Episode

ROCK_DENSITY = 0.09         # one guess for every map type, so it gives no hint


def situation(belief, initial_battery):
    """Facts the rover can see for itself. Never uses the hidden map."""
    r, c = belief.pos
    beside = [(r + dr, c + dc) for dr, dc in MOVES.values()]
    share = belief.time_left / initial_battery
    return {
        "battery": "high" if share > 2 / 3 else "medium" if share > 1 / 3 else "low",
        "target": bool(belief.known_targets),
        "trap": any(belief.terrain.get(cell) == "hazard" for cell in beside),
        "edge": any(0 <= x < belief.size and 0 <= y < belief.size
                    and any((x + dr, y + dc) not in belief.terrain
                            and 0 <= x + dr < belief.size and 0 <= y + dc < belief.size
                            for dr, dc in MOVES.values())
                    for x, y in beside if belief.terrain.get((x, y)) in ("free", "hazard")),
    }


class ChoicePlanner:
    """At each step, think() says whether to run MCTS or take greedy's move."""

    def __init__(self, mcts, think, initial_battery):
        self.mcts = mcts
        self.think = think
        self.initial_battery = initial_battery
        self.steps = []

    def plan(self, belief):
        facts = situation(belief, self.initial_battery)
        greedy = greedy_action(belief, actions=self.mcts.actions)
        thinks = bool(self.think(facts))
        decision = self.mcts.plan(belief) if thinks else Decision(greedy)
        stats = decision.action_stats
        self.steps.append(dict(
            facts, time_left=round(belief.time_left, 6), explored=len(belief.terrain),
            targets_left=belief.remaining_targets, score=belief.score, think=thinks,
            sims=decision.simulations, greedy=greedy, action=decision.action,
            top=max(stats, key=lambda a: (stats[a]["visits"] > 0, stats[a]["value"],
                                          stats[a]["visits"], a == greedy)) if stats else None))
        return decision


def run_mission(job, think):
    """job: family, seed, price, sims, planner_seed, margin, charge_future."""
    config = DemoConfig(family=job["family"], seed=job["seed"], sim_price=job["price"],
                        planner_seed=job["planner_seed"])
    gmap = generate_map(MapSpec(size=config.size, family=config.family,
                                n_rewards=config.n_rewards, tightness=config.tightness), config.seed)
    episode = Episode(gmap, config, job["rover"], job["sims"])
    mcts = MCTSPlanner(simulations=job["sims"], sim_price=config.sim_price,
                       max_depth=config.max_depth, seed=config.planner_seed,
                       wall_density=ROCK_DENSITY, charge_future=job["charge_future"],
                       switch_margin=job["margin"])
    episode.planner = ChoicePlanner(mcts, think, episode.initial_battery)
    started = time.perf_counter()
    while not episode.finished:
        episode.advance()
        del episode.frames[:-1]                 # frames are only for the window
    summary = episode.summary()
    assert abs(summary["initial_battery"] - summary["movement_energy"]
               - summary["planning_energy"] - summary["battery_remaining"]) < 1e-6
    assert summary["score"] == 10 * summary["samples_collected"] - 2 * summary["hazards"]
    return {**job, **{k: summary[k] for k in (
        "score", "samples_collected", "hazards", "steps", "simulations", "initial_battery",
        "battery_remaining", "movement_energy", "planning_energy", "end_reason")},
        "detour": gmap.detour, "greedy_measure": gmap.greedy, "seconds": time.perf_counter() - started,
        "log": episode.planner.steps}


def run_all(jobs, work, path, processes=None):
    """Run work(job) on every core and save each result as soon as it is ready."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = {json.dumps(job, sort_keys=True): job for job in jobs}
    done = {json.dumps(row["job"], sort_keys=True) for row in load(path)}
    todo = [job for key, job in jobs.items() if key not in done]
    print(f"{len(jobs)} missions, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    started = time.time()
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("a") as out:             # a run stopped halfway through a line
            out.write("\n")
    with path.open("a") as out, Pool(processes or os.cpu_count()) as pool:
        for n, (job, row) in enumerate(pool.imap_unordered(_Work(work), todo), 1):
            out.write(json.dumps({"job": job, **row}) + "\n")
            out.flush()
            if n % 100 == 0 or n == len(todo):
                spent = time.time() - started
                print(f"{n}/{len(todo)} done, {spent / 60:.0f} min so far, about "
                      f"{spent / n * (len(todo) - n) / 60:.0f} min left", flush=True)


class _Work:
    def __init__(self, work):
        self.work = work

    def __call__(self, job):
        return job, self.work(job)


def load(path):
    rows = []
    if Path(path).exists():
        with open(path) as stream:
            for line in stream:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:    # the last line of a stopped run
                    continue
    return rows
