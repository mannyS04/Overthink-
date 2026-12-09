"""Seeded rover environment. Only the terrain is visible from a distance."""
from collections import deque
from dataclasses import dataclass
from enum import Enum
import random

SIZE = 25
START = (12, 12)
HAZARD_RATE = 0.05
Cell = tuple[int, int]


class Terrain(Enum):
    ROCKY = "Rocky"
    CRATER = "Crater"
    BASIN = "Basin"
    FLAT = "Flat"


TerrainMap = tuple[tuple[Terrain, ...], ...]


class Feature(Enum):
    EMPTY = "empty"
    SAMPLE = "sample"
    HAZARD = "hazard"


def neighbours(cell: Cell):
    row, col = cell
    for r, c in ((row - 1, col), (row, col - 1), (row, col + 1), (row + 1, col)):
        if 0 <= r < SIZE and 0 <= c < SIZE:
            yield r, c


def terrain_regions(rng: random.Random) -> TerrainMap:
    """Grow each region from one seed through four-neighbor cells."""
    cells = [(r, c) for r in range(SIZE) for c in range(SIZE)]
    owners = dict(zip(rng.sample(cells, len(Terrain)), Terrain))
    queue = deque(owners)
    while queue:
        cell = queue.popleft()
        for other in neighbours(cell):
            if other not in owners:
                owners[other] = owners[cell]
                queue.append(other)
    return tuple(tuple(owners[r, c] for c in range(SIZE)) for r in range(SIZE))


class Environment:
    def __init__(self, terrain: TerrainMap, hazards: frozenset[Cell], samples: frozenset[Cell]):
        self.terrain = terrain
        self.position = START
        self._hazards = hazards
        self._samples = samples

    def camera(self) -> dict[Cell, Feature]:
        """Report original cell contents, including previously collected samples."""
        row, col = self.position
        reading = {}
        for r in range(max(0, row - 2), min(SIZE, row + 3)):
            reach = 2 - abs(r - row)
            for c in range(max(0, col - reach), min(SIZE, col + reach + 1)):
                cell = (r, c)
                if cell in self._hazards:
                    reading[cell] = Feature.HAZARD
                elif cell in self._samples:
                    reading[cell] = Feature.SAMPLE
                else:
                    reading[cell] = Feature.EMPTY
        return reading

    def move(self, destination: Cell) -> None:
        if destination not in neighbours(self.position):
            raise ValueError("Move must enter an adjacent cell on the map")
        self.position = destination


def generate_map(seed: int) -> Environment:
    rng = random.Random(seed)
    terrain = terrain_regions(rng)
    cells = [(r, c) for r in range(SIZE) for c in range(SIZE)]
    hazards = frozenset(cell for cell in cells if cell != START and rng.random() < HAZARD_RATE)
    rates = dict(zip(Terrain, rng.sample((0.35, 0.15, 0.02, 0.02), len(Terrain))))
    samples = frozenset((r, c) for r, c in cells
                        if (r, c) not in hazards and rng.random() < rates[terrain[r][c]])
    return Environment(terrain, hazards, samples)
