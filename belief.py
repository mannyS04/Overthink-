"""Permanent camera history and Beta beliefs about samples on safe cells."""
from dataclasses import dataclass

from gridworld import Cell, Feature, Terrain, TerrainMap


@dataclass
class Beta:
    alpha: int = 1
    beta: int = 1

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


class Belief:
    def __init__(self, terrain: TerrainMap, *, flat: bool = False):
        self.terrain = terrain
        self.observed: dict[Cell, Feature] = {}
        pooled = Beta()
        self.rates = {kind: pooled if flat else Beta() for kind in Terrain}

    def observe(self, reading: dict[Cell, Feature]) -> dict[Cell, Feature]:
        new = {cell: feature for cell, feature in reading.items() if cell not in self.observed}
        for (row, col), feature in new.items():
            rate = self.rates[self.terrain[row][col]]
            if feature == Feature.SAMPLE:
                rate.alpha += 1
            elif feature == Feature.EMPTY:
                rate.beta += 1
        self.observed.update(new)
        return new
