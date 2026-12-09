import unittest

from belief import Belief
from gridworld import Feature, START, generate_map
from navigation import astar, candidates, greedy, sector


class NavigationTests(unittest.TestCase):
    def test_minimum_weight_with_driving_budget(self):
        observed = {(12, 13): Feature.HAZARD, (12, 14): Feature.HAZARD}
        goal = (12, 15)
        detour = astar(START, goal, observed, 5)
        self.assertEqual((len(detour.path), detour.cost), (5, 5))
        self.assertFalse(set(detour.path) & observed.keys())
        direct = astar(START, goal, observed, 4.5)
        self.assertEqual(direct.path, ((12, 13), (12, 14), goal))
        self.assertEqual(direct.cost, 7)
        self.assertIsNone(astar(START, goal, observed, 2.9))

    def test_sector_diagonals_use_rows(self):
        points = [(9, 9), (15, 15), (13, 10), (11, 14)]
        self.assertEqual([sector(START, p) for p in points], ["north", "south", "west", "east"])

    def test_frontier_ties_duplicates_and_sample_priority(self):
        world = generate_map(1)
        belief = Belief(world.terrain)
        reading = dict.fromkeys(world.camera(), Feature.EMPTY)
        targets = [(10, 12), (11, 11), (11, 13), (12, 10), (14, 12)]
        reading.update(dict.fromkeys(targets, Feature.SAMPLE))
        belief.observe(reading)
        choices = candidates(START, 2, belief, set())
        self.assertEqual([w.cell for w in choices if w.sample], targets[:4])
        self.assertEqual({w.cell for w in choices if not w.sample}, {(12, 14), (13, 11)})
        self.assertEqual(len({w.cell for w in choices}), len(choices))
        self.assertEqual(greedy(choices).cell, (10, 12))
        self.assertEqual(candidates(START, 1, belief, set()), [])
        collected = candidates(START, 2, belief, set(targets))
        self.assertFalse(any(w.sample for w in collected))
        self.assertEqual(greedy(collected).cell, (10, 12))

    def test_greedy_prefers_a_farther_sample_to_a_near_frontier(self):
        belief = Belief(generate_map(1).terrain)
        belief.observe({(12, 13): Feature.EMPTY, (12, 15): Feature.SAMPLE})
        self.assertEqual(greedy(candidates(START, 3, belief, set())).cell, (12, 15))
        self.assertEqual(greedy(candidates(START, 2, belief, set())).cell, (12, 13))

    def test_sample_under_rover_needs_two_steps(self):
        world = generate_map(1)
        belief = Belief(world.terrain)
        reading = dict.fromkeys(world.camera(), Feature.EMPTY)
        reading[START] = Feature.SAMPLE
        belief.observe(reading)
        self.assertFalse(candidates(START, 1, belief, set()))
        choice = greedy(candidates(START, 2, belief, set()))
        self.assertTrue(choice.sample)
        self.assertEqual(choice.route.path, ((11, 12), START))
