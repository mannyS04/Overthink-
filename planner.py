"""Buy complete batches to compare the next waypoint."""
from dataclasses import dataclass
from decimal import Decimal
import math
import random

from navigation import greedy

BATCH = 20
CAP = 200
POLICIES = {"greedy": 0, "fixed-20": 20, "fixed-60": 60, "fixed-200": 200, "adaptive": CAP}


@dataclass
class Stats:
    visits: int = 0
    total: int = 0
    squares: int = 0

    def add(self, score):
        self.visits += 1
        self.total += score
        self.squares += score * score

    @property
    def mean(self):
        return self.total / self.visits

    @property
    def variance(self):
        n = self.visits
        return (n * self.squares - self.total ** 2) / (n * (n - 1))

    def record(self, cell):
        return {"cell": cell, "visits": self.visits, "mean": self.mean, "variance": self.variance}


def batch_value(stat, gap):
    tau = math.sqrt(BATCH * stat.variance / (stat.visits * (stat.visits + BATCH)))
    if not tau:
        return 0.0
    z = gap / tau
    return max(0.0, tau * math.exp(-z*z/2) / math.sqrt(2*math.pi)
               - gap * math.erfc(z / math.sqrt(2)) / 2)


class Planner:
    def __init__(self, policy="greedy", price=0, planner_seed=0, threshold=1, flat_belief=False,
                 *, posterior_mean=False):
        self.cap = POLICIES[policy]
        self.policy = policy
        self.price = Decimal(str(price))
        self.threshold = Decimal(str(threshold))
        if any(not n.is_finite() or n < 0 for n in (self.price, self.threshold)):
            raise ValueError("Price and threshold must be finite and nonnegative")
        self.flat_belief = flat_belief
        self.posterior_mean = posterior_mean
        self.rng = random.Random(planner_seed)

    def rollout_skip_reason(self, choices, battery):
        if self.cap == 0:
            return "greedy"
        if any(waypoint.sample for waypoint in choices):
            return "reachable_sample"
        if len(choices) < 2:
            return "sole_candidate" if choices else "no_candidates"
        if battery < 1 + BATCH * self.price:
            return "unaffordable"
        return None

    def decide(self, choices, battery, simulate, *, batch_trace=None):
        choices = sorted(choices, key=lambda w: w.cell)
        battery = Decimal(str(battery))
        log = dict(candidate_count=len(choices), battery_before=float(battery),
                   simulations_bought=0, affordable_20=battery >= 1 + BATCH * self.price,
                   affordable_200=battery >= 1 + CAP * self.price,
                   first_batch_gap=None, first_batch=None, first_batch_all_zero_variance=None,
                   final_estimates=None)
        skip = self.rollout_skip_reason(choices, battery)
        if skip is not None:
            log["stop"] = skip
            return greedy(choices), log

        stats = [Stats() for _ in choices]
        def visit(i):
            stats[i].add(simulate(choices[i], self.rng.getrandbits(64)))

        for j in range(BATCH):
            visit(j % len(choices))
        bought = BATCH
        allocation = None  # The first batch visits every candidate.
        while True:
            order = sorted(range(len(choices)), key=lambda i: -stats[i].mean)
            best, second = order[:2]
            gap = stats[best].mean - stats[second].mean
            if bought == BATCH:
                log["first_batch_gap"] = gap
                log["first_batch"] = [s.record(w.cell) for s, w in zip(stats, choices)]
                log["first_batch_all_zero_variance"] = all(s.variance == 0 for s in stats)
            if bought == self.cap:
                log["stop"] = "cap"
            elif battery < 1 + (bought + BATCH) * self.price:
                log["stop"] = "unaffordable"
            if "stop" in log and batch_trace is None:
                break
            values = [batch_value(s, gap if i == best else stats[best].mean - s.mean)
                      for i, s in enumerate(stats)]
            i = max(range(len(values)), key=values.__getitem__)
            if batch_trace is not None:
                batch_trace.append(dict(bought=bought, allocation=allocation,
                                        next_candidate=choices[i].cell, max_voi=values[i]))
            if "stop" in log:
                break
            if self.policy == "adaptive" and values[i] <= float(self.threshold * BATCH * self.price):
                log["stop"] = "threshold"
                break
            allocation = choices[i].cell
            for _ in range(BATCH):
                visit(i)
            bought += BATCH
        log["simulations_bought"] = bought
        log["final_estimates"] = [s.record(w.cell) for s, w in zip(stats, choices)]
        return choices[best], log
