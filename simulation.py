"""Shared autonomous mission loop for the desktop demo and experiments.

Only the mission controller owns the real environment. Policies receive an
observation-derived BeliefState; the hidden map is available only for simulation
and optional spectator/result exports.
"""

import csv
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from belief import BeliefState
from gridworld import FAMILIES, MOVES, GridEnv, MapSpec, generate_map
from mcts import Decision, MCTSPlanner
from navigation import greedy_action


@dataclass(frozen=True)
class DemoConfig:
    size: int = 10
    family: str = "scattered"
    seed: int = 1
    n_rewards: int = 6
    tightness: float = 0.5
    sim_price: float = 0.01
    budgets: tuple[int, ...] = (20, 50, 200)
    sensor_radius: int = 1
    max_depth: int = 20
    planner_seed: int = 0
    actions: tuple[str, ...] = tuple(MOVES)

    def __post_init__(self):
        if type(self.size) is not int or self.size < 2:
            raise ValueError("size must be an integer of at least two")
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        if type(self.n_rewards) is not int or not 1 <= self.n_rewards <= self.size ** 2:
            raise ValueError("n_rewards must be a positive integer no larger than the map")
        if not math.isfinite(self.tightness) or self.tightness <= 0:
            raise ValueError("tightness must be positive and finite")
        if not math.isfinite(self.sim_price) or self.sim_price < 0:
            raise ValueError("sim_price must be nonnegative and finite")
        if (not self.budgets or len(set(self.budgets)) != len(self.budgets)
                or any(type(n) is not int or n < 0 for n in self.budgets)):
            raise ValueError("budgets must contain distinct nonnegative integers")
        if type(self.sensor_radius) is not int or self.sensor_radius < 0:
            raise ValueError("sensor_radius must be a nonnegative integer")
        if type(self.max_depth) is not int or self.max_depth < 1:
            raise ValueError("max_depth must be a positive integer")
        if (not self.actions or len(set(self.actions)) != len(self.actions)
                or any(action not in MOVES for action in self.actions)):
            raise ValueError("actions must be distinct commands supported by GridEnv")


class Episode:
    """One real mission, independent of all other agents in the comparison."""

    def __init__(self, gmap, config, label="Greedy", budget=None):
        self.config = config
        self.label = label
        self.budget = budget
        self.env = GridEnv(gmap, reward=10.0, hazard_penalty=2.0,
                           sim_price=config.sim_price, sensor_radius=config.sensor_radius)
        self.belief = BeliefState(config.size, config.n_rewards)
        self.belief.update(self.env.reset())
        self.initial_battery = self.env.time_left
        self.path = [self.belief.pos]
        self.movement_energy = 0.0
        self.planning_energy = 0.0
        self.planning_seconds = 0.0
        self.stop_reason = None
        self.latest_decision = None
        self.frames = []
        self.planner = None if budget is None else MCTSPlanner(
            simulations=budget, sim_price=config.sim_price, max_depth=config.max_depth,
            seed=config.planner_seed, actions=config.actions,
            wall_density=0.12 if config.family in ("scattered", "rooms") else 0.06,
            hazard_density=0.05, sensor_radius=config.sensor_radius,
            reward=10.0, hazard_penalty=2.0)
        self.frames.append(self._frame())

    @property
    def finished(self):
        return self.env.done

    def advance(self):
        """Perform one autonomous planning/action/observation cycle."""
        if self.finished:
            return self.frames[-1]

        if self.env.time_left < 1.0:
            # Leave an unusable fractional battery remainder visible in the
            # ledger, rather than reporting it as driving or planning energy.
            self.latest_decision = None
            return self._stop("insufficient_energy")

        started = time.perf_counter()
        if self.planner is None:
            decision = Decision(action=greedy_action(self.belief, actions=self.config.actions))
        else:
            decision = self.planner.plan(self.belief)
        self.planning_seconds += time.perf_counter() - started
        self.latest_decision = decision
        if type(decision.simulations) is not int or decision.simulations < 0:
            raise RuntimeError("planner returned an invalid completed simulation count")
        if decision.simulations > (self.budget or 0):
            raise RuntimeError("planner exceeded its configured simulation budget")
        cost = decision.simulations * self.config.sim_price
        if cost > self.env.time_left - 1.0 + 1e-9:
            raise RuntimeError("planner did not reserve enough energy for one move")
        if decision.action is not None and decision.action not in self.config.actions:
            raise RuntimeError("policy returned an action outside the configured action interface")

        self.env.charge_thinking(decision.simulations)
        self.planning_energy = self.env.sims * self.config.sim_price
        # Compute from totals to avoid repeated fractional additions ending a
        # mission just below an integer energy boundary due to roundoff.
        self.env.time_used = round(self.env.walk_steps + self.planning_energy, 12)

        if decision.action is None:
            return self._stop("no_legal_actions")

        obs = self.env.step(decision.action, budget=decision.simulations)
        self.movement_energy = float(self.env.walk_steps)
        self.env.time_used = round(self.movement_energy + self.planning_energy, 12)
        obs["time_left"] = self.env.time_left
        self.belief.update(obs)
        self.path.append(self.belief.pos)
        if self.env.done:
            self.stop_reason = self.env.end_reason
        self.frames.append(self._frame())
        return self.frames[-1]

    def _stop(self, reason):
        # Mission-controller termination is separate from policy selection.
        self.env._finish(reason)
        self.stop_reason = reason
        self.belief.update(self.env._obs())
        self.frames.append(self._frame())
        return self.frames[-1]

    def _frame(self):
        decision = asdict(self.latest_decision) if self.latest_decision is not None else None
        return {
            "label": self.label, "step": self.env.walk_steps,
            "pos": list(self.belief.pos), "time_left": self.env.time_left,
            "initial_battery": self.initial_battery, "total_targets": self.config.n_rewards,
            "score": self.belief.score,
            "discovered": [list(cell) for cell in sorted(self.belief.discovered)],
            "collected": [list(cell) for cell in sorted(self.belief.collected)],
            "terrain": [{"cell": list(cell), "kind": kind}
                        for cell, kind in sorted(self.belief.terrain.items())],
            "probabilities": self.belief.target_probabilities(),
            "path": [list(cell) for cell in self.path],
            "movement_energy": self.movement_energy,
            "planning_energy": self.planning_energy,
            "simulations": self.env.sims, "done": self.finished,
            "end_reason": self.stop_reason or self.env.end_reason,
            "decision": decision,
        }

    def summary(self):
        return {
            "label": self.label, "budget": self.budget,
            "family": self.config.family, "map_seed": self.config.seed,
            "planner_seed": self.config.planner_seed, "sim_price": self.config.sim_price,
            "score": self.env.score, "samples_collected": len(self.belief.collected),
            "hazards": self.env.hazards_entered, "steps": self.env.walk_steps,
            "simulations": self.env.sims, "initial_battery": self.initial_battery,
            "battery_remaining": self.env.time_left,
            "movement_energy": self.movement_energy, "planning_energy": self.planning_energy,
            "planning_seconds": self.planning_seconds,
            "done": self.finished, "end_reason": self.stop_reason or self.env.end_reason,
        }


class ComparisonSession:
    """Paired greedy/MCTS runs on exactly the same generated world."""

    def __init__(self, config=None):
        self.config = config or DemoConfig()
        spec = MapSpec(size=self.config.size, family=self.config.family,
                       n_rewards=self.config.n_rewards, tightness=self.config.tightness)
        self.gmap = generate_map(spec, self.config.seed)
        self.episodes = [Episode(self.gmap, self.config)]
        self.episodes.extend(Episode(self.gmap, self.config, f"MCTS {budget}", budget)
                             for budget in self.config.budgets)

    @property
    def finished(self):
        return all(episode.finished for episode in self.episodes)

    def advance(self):
        return [episode.advance() for episode in self.episodes if not episode.finished]

    def run(self):
        while not self.finished:
            self.advance()
        return self.summaries()

    def summaries(self):
        baseline = self.episodes[0].env.score
        return [dict(episode.summary(), score_gain_vs_greedy=episode.env.score - baseline)
                for episode in self.episodes]

    def to_dict(self):
        return {
            "version": 1, "config": asdict(self.config),
            "model": "Flat fixed-count targets; independent unseen terrain; finite-depth MCTS",
            "map": {"size": self.gmap.size, "family": self.gmap.family, "seed": self.gmap.seed,
                    "grid": self.gmap.grid, "start": self.gmap.start,
                    "rewards": self.gmap.rewards, "initial_battery": self.gmap.clock},
            "summaries": self.summaries(),
            "episodes": [{"label": episode.label, "frames": episode.frames}
                         for episode in self.episodes],
        }

    def export(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
        return path


def run_experiments(config, families, seeds, prices, output_path):
    """Run paired trials and write raw CSV plus aggregate statistics JSON."""
    rows = []
    for family in families:
        for seed in seeds:
            for price in prices:
                trial = ComparisonSession(replace(config, family=family, seed=seed, sim_price=price))
                rows.extend(trial.run())
    if not rows:
        raise ValueError("experiments require at least one family, seed, and planning price")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    groups = {}
    for row in rows:
        groups.setdefault((row["family"], row["sim_price"], row["label"]), []).append(row)
    aggregates = []
    for (family, price, label), group in sorted(groups.items()):
        scores = [row["score"] for row in group]
        gains = [row["score_gain_vs_greedy"] for row in group]
        aggregates.append({
            "family": family, "sim_price": price, "label": label, "trials": len(group),
            "mean_score": statistics.mean(scores),
            "score_stddev": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "mean_score_gain_vs_greedy": statistics.mean(gains),
            "score_gain_stddev": statistics.stdev(gains) if len(gains) > 1 else 0.0,
            "mean_samples": statistics.mean(row["samples_collected"] for row in group),
            "mean_movement_energy": statistics.mean(row["movement_energy"] for row in group),
            "mean_planning_energy": statistics.mean(row["planning_energy"] for row in group),
        })
    aggregate_path = output_path.with_name(output_path.stem + "_summary.json")
    aggregate_path.write_text(json.dumps(aggregates, indent=2, allow_nan=False), encoding="utf-8")
    return rows, aggregates
