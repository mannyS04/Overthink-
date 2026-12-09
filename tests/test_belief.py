import unittest

from belief import Belief
from gridworld import Feature, Terrain, generate_map


class BeliefTests(unittest.TestCase):
    def test_counts_first_observations_by_terrain(self):
        terrain = generate_map(3).terrain
        belief = Belief(terrain)
        for k in Terrain:
            self.assertEqual(belief.rates[k].mean, 0.5)
        for k in Terrain:
            cells = [(r, c) for r, row in enumerate(terrain)
                     for c, kind in enumerate(row) if kind == k][:4]
            reading = dict(zip(cells, [Feature.SAMPLE, Feature.EMPTY, Feature.EMPTY, Feature.HAZARD]))
            self.assertEqual(belief.observe(reading), reading)
            self.assertEqual(belief.observe(reading), {})
            self.assertEqual((belief.rates[k].alpha, belief.rates[k].beta), (2, 3))
            self.assertEqual(belief.rates[k].mean, 2 / 5)
        self.assertEqual(len(belief.observed), 16)

    def test_flat_belief_pools_only_first_safe_observations(self):
        terrain = generate_map(1).terrain
        belief = Belief(terrain, flat=True)
        cells = [next((r, c) for r, row in enumerate(terrain)
                      for c, kind in enumerate(row) if kind == k) for k in Terrain]
        reading = dict(zip(cells, [Feature.EMPTY, Feature.SAMPLE, Feature.HAZARD, Feature.EMPTY]))
        belief.observe(reading)
        belief.observe(reading)
        for rate in belief.rates.values():
            self.assertEqual((rate.alpha, rate.beta), (2, 3))
