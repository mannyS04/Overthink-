"""Drive the greedy rover on a freshly generated map."""
from dataclasses import dataclass

from belief import Belief
from gridworld import Cell, Environment, Feature, generate_map
from navigation import Waypoint, candidates, greedy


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


class Mission:
    def __init__(self, world: Environment):
        self._world = world
        self.belief = Belief(world.terrain)
        self.belief.observe(world.camera())
        self.battery = 100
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

    def drive(self, waypoint: Waypoint) -> None:
        for i, destination in enumerate(waypoint.route.path):
            new = self.move(destination)
            if not waypoint.sample and Feature.SAMPLE in new.values():
                break
            if any(new.get(cell) == Feature.HAZARD for cell in waypoint.route.path[i + 1:]):
                break

    def run(self) -> Result:
        decisions = 0
        while self.battery >= 1:
            choices = candidates(self.position, self.battery, self.belief, self.collected)
            waypoint = greedy(choices)
            if waypoint is None:
                break
            decisions += 1
            self.drive(waypoint)
        reason = "battery exhausted" if self.battery < 1 else "no reachable candidates"
        return Result(self.score, len(self.collected), self.hazard_entries, self.moves,
                      self.battery, len(self.belief.observed), decisions, reason)


def run_seed(seed: int) -> Result:
    return Mission(generate_map(seed)).run()
