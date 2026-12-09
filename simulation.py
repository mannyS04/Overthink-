"""Run a rover episode with a shared driving and planning battery."""
from copy import copy, deepcopy
from dataclasses import dataclass
from decimal import Decimal

from belief import Belief
from gridworld import Cell, Environment, Feature, SIZE, generate_map
from navigation import Waypoint, candidates
from planner import Planner
from rollout import Rollouts


@dataclass(frozen=True)
class Result:
    score: int
    samples: int
    hazard_entries: int
    moves: int
    battery: float
    observed: int
    decisions: int
    termination: str
    driving_battery: int
    planning_battery: float
    fraction_observed: float
    decision_log: list[dict]


class Mission:
    def __init__(self, world: Environment, planner: Planner | None = None):
        self._world = world
        self.planner = planner or Planner()
        self.belief = Belief(world.terrain, flat=self.planner.flat_belief)
        self.belief.observe(world.camera())
        self.battery = 100
        self.planning_battery = Decimal(0)
        self.moves = 0
        self.hazard_entries = 0
        self.collected: set[Cell] = set()

    @property
    def position(self) -> Cell:
        return self._world.position

    @property
    def score(self) -> int:
        return 10 * len(self.collected) - 2 * self.hazard_entries

    def move(self, destination: Cell) -> dict[Cell, Feature]:
        if self.battery < 1:
            raise ValueError("A move needs one battery unit")
        self._world.move(destination)
        self.battery -= 1
        self.moves += 1
        # The previous camera reading covers every possible next step.
        feature = self.belief.observed[destination]
        if feature == Feature.SAMPLE:
            self.collected.add(destination)
        elif feature == Feature.HAZARD:
            self.hazard_entries += 1
        return self.belief.observe(self._world.camera())

    def drive_steps(self, waypoint: Waypoint):
        """Yield each driven cell after its camera and belief updates."""
        for i, destination in enumerate(waypoint.route.path):
            if self.battery < 1:
                break
            new = self.move(destination)
            yield destination
            if not waypoint.sample and Feature.SAMPLE in new.values():
                break
            if any(new.get(cell) == Feature.HAZARD for cell in waypoint.route.path[i + 1:]):
                break

    def drive(self, waypoint: Waypoint) -> None:
        for _ in self.drive_steps(waypoint):
            pass

    def fork(self, planner: Planner) -> "Mission":
        branch = copy(self)
        branch._world = copy(self._world)
        branch.belief = deepcopy(self.belief)
        branch.collected = self.collected.copy()
        branch.planner = planner
        return branch

    def charge_planning(self, charge: Decimal) -> None:
        if charge < 0 or self.battery - charge < 1:
            raise ValueError("Planning must leave battery for one real move")
        self.planning_battery += charge
        self.battery -= charge

    def choose_waypoint(self, choices, *, batch_trace=None):
        simulate = None
        if self.planner.rollout_skip_reason(choices, self.battery) is None:
            simulate = Rollouts(self.belief, self.collected, self.position, self.battery,
                                self.planner.flat_belief, posterior_mean=self.planner.posterior_mean)
        waypoint, record = self.planner.decide(choices, self.battery, simulate, batch_trace=batch_trace)
        self.charge_planning(record["simulations_bought"] * self.planner.price)
        record.update(position=self.position, waypoint=waypoint.cell)
        return waypoint, record

    def run(self, *, on_decision=None) -> Result:
        records = []
        while self.battery >= 1:
            choices = candidates(self.position, self.battery, self.belief, self.collected)
            if not choices:
                break
            if on_decision is not None:
                on_decision(self, choices, len(records))
            waypoint, record = self.choose_waypoint(choices)
            records.append(record)
            self.drive(waypoint)
        reason = "battery exhausted" if self.battery < 1 else "no reachable candidates"
        observed = len(self.belief.observed)
        return Result(self.score, len(self.collected), self.hazard_entries, self.moves,
                      float(self.battery), observed, len(records), reason, self.moves,
                      float(self.planning_battery), observed / SIZE**2, records)


def run_seed(seed: int, **planner_settings) -> Result:
    return Mission(generate_map(seed), Planner(**planner_settings)).run()
