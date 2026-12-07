"""Checks for hypothetical world sampling and observation-only navigation."""

import random
import unittest
from copy import deepcopy

from belief import BeliefState
from gridworld import FREE, HAZARD, WALL, GridEnv, MapSpec, generate_map
from navigation import available_actions, greedy_action
from sampler import WorldSampler


def observed_belief(size=3, count=1, pos=(1, 1), cells=None, collected=False):
    belief = BeliefState(size, count)
    belief.update({"pos": pos, "time_left": 20.0, "score": 10.0 if collected else 0.0,
                   "done": False, "reward": 10.0 if collected else 0.0,
                   "new_cells": cells or {pos: {"kind": "free", "reward": False}}})
    return belief


def cell(kind="free", target=False):
    return {"kind": kind, "reward": target}


class SamplerTests(unittest.TestCase):
    def test_fixed_count_preserves_facts_and_collection(self):
        belief = observed_belief(count=3, cells={(1, 1): cell(target=True),
                                               (0, 0): cell(target=True),
                                               (0, 1): cell("wall"),
                                               (2, 2): cell("hazard")}, collected=True)
        before = deepcopy(belief)
        env = WorldSampler().sample(belief, random.Random(7), time_left=8.5)
        self.assertEqual(len(env._map.rewards), 3)
        self.assertTrue(belief.discovered <= set(env._map.rewards))
        self.assertEqual(env._map.grid[0][1], WALL)
        self.assertEqual(env._map.grid[2][2], HAZARD)
        self.assertTrue(all(env._map.grid[r][c] == FREE for r, c in env._map.rewards))
        self.assertEqual(env.collected, {(1, 1)})
        self.assertEqual(env.known_rewards, belief.discovered)
        self.assertEqual(env.pos, belief.pos)
        self.assertEqual(env.time_left, 8.5)
        self.assertEqual(env.score, 10.0)
        self.assertEqual(belief, before)

    def test_sampling_exposes_only_the_existing_memory(self):
        belief = observed_belief()
        env = WorldSampler(sensor_radius=1).sample(belief, random.Random(0))
        self.assertEqual(env.known, {(1, 1): FREE})
        self.assertEqual(env.known_rewards, set())
        self.assertEqual(env.walk_steps, 0)
        self.assertEqual(env.sims, 0)

    def test_target_sampling_is_without_replacement_and_reproducible(self):
        belief = observed_belief(count=4)
        sampler = WorldSampler(wall_density=1.0, hazard_density=0.0)
        env = sampler.sample(belief, random.Random(42))
        same = sampler.sample(belief, random.Random(42))
        self.assertEqual(env._map, same._map)
        self.assertEqual(len(set(env._map.rewards)), 4)
        self.assertTrue(all(env._map.grid[r][c] == FREE for r, c in env._map.rewards))
        self.assertTrue(all(env._map.grid[r][c] == WALL
                            for r, c in belief.candidates - set(env._map.rewards)))

    def test_simulated_step_observations_update_a_belief_consistently(self):
        real = GridEnv(generate_map(MapSpec(n_rewards=6), 1))
        belief = BeliefState(10, 6)
        belief.update(real.reset())
        simulated = WorldSampler().sample(belief, random.Random(3))
        local = deepcopy(belief)
        for action in "EESSWWNN":
            local.update(simulated.step(action))
            self.assertEqual(local.collected, simulated.collected)
            self.assertEqual(local.discovered, simulated.known_rewards)
            self.assertAlmostEqual(sum(map(sum, local.target_probabilities())), local.remaining_targets)
        self.assertEqual(real.walk_steps, 0)
        self.assertEqual(real.time_left, 44.0)

    def test_flat_target_frequencies_match_the_marginal_model(self):
        belief = observed_belief(size=2, count=1, pos=(0, 0))
        rng = random.Random(19)
        counts = {candidate: 0 for candidate in belief.candidates}
        sampler = WorldSampler()
        for _ in range(1200):
            env = sampler.sample(belief, rng)
            for target in env._map.rewards:
                counts[target] += 1
        self.assertTrue(all(340 < count < 460 for count in counts.values()), counts)

    def test_invalid_probabilities_or_uninitialized_belief_are_rejected(self):
        for wall, hazard in ((-0.1, 0.1), (0.8, 0.3), (float("nan"), 0.0)):
            with self.assertRaises(ValueError):
                WorldSampler(wall_density=wall, hazard_density=hazard)
        with self.assertRaises(ValueError):
            WorldSampler().sample(BeliefState(3, 1), random.Random(0))


class NavigationTests(unittest.TestCase):
    def test_available_actions_filter_bounds_and_known_walls(self):
        belief = observed_belief(pos=(0, 0), cells={(0, 0): cell(), (0, 1): cell("wall")})
        self.assertEqual(available_actions(belief), ["S"])
        with self.assertRaises(ValueError):
            available_actions(belief, ("jump",))

    def test_nearest_known_target_takes_priority_over_exploration(self):
        belief = observed_belief(cells={(1, 1): cell(), (1, 2): cell(target=True)})
        self.assertEqual(greedy_action(belief), "E")

    def test_routes_go_around_known_walls(self):
        cells = {(r, c): cell() for r in range(3) for c in range(3)}
        cells[(1, 1)] = cell("wall")
        cells[(1, 2)] = cell(target=True)
        belief = observed_belief(pos=(1, 0), cells=cells)
        self.assertIn(greedy_action(belief), ("N", "S"))

    def test_equal_length_routes_prefer_fewer_hazards(self):
        cells = {(r, c): cell() for r in range(3) for c in range(3)}
        cells[(1, 1)] = cell("wall")
        cells[(0, 0)] = cell("hazard")
        cells[(1, 2)] = cell(target=True)
        belief = observed_belief(pos=(1, 0), cells=cells)
        self.assertEqual(greedy_action(belief), "S")

    def test_moves_toward_a_known_frontier(self):
        cells = {(0, 0): cell(), (0, 1): cell(), (1, 0): cell("wall")}
        belief = observed_belief(pos=(0, 0), cells=cells)
        self.assertEqual(greedy_action(belief), "E")

    def test_zero_radius_sensor_enters_an_unknown_neighbor(self):
        belief = observed_belief(pos=(0, 0))
        self.assertIn(greedy_action(belief), ("S", "E"))

    def test_trapped_or_finished_rover_has_no_action(self):
        belief = observed_belief(cells={(1, 1): cell(), (0, 1): cell("wall"),
                                      (2, 1): cell("wall"), (1, 0): cell("wall"),
                                      (1, 2): cell("wall")})
        self.assertIsNone(greedy_action(belief))
        belief = observed_belief(count=1, cells={(1, 1): cell(target=True)}, collected=True)
        self.assertIsNone(greedy_action(belief))

    def test_action_adapter_respects_a_restricted_move_set(self):
        belief = observed_belief()
        self.assertEqual(greedy_action(belief, actions=("W",)), "W")


if __name__ == "__main__":
    unittest.main()
