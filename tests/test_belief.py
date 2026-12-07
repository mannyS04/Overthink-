"""Belief checks. Run with: python -m unittest -v tests.test_belief"""

import unittest
from copy import deepcopy

from belief import BeliefState
from gridworld import FAMILIES, KIND_NAMES, GridEnv, MapSpec, generate_map


def observation(new_cells=None, pos=(0, 0), reward=0.0, score=0.0, time_left=20.0, done=False):
    return {"pos": pos, "time_left": time_left, "score": score,
            "new_cells": new_cells or {}, "bumped": False, "reward": reward,
            "penalty": 0.0, "done": done}


def reading(kind="free", reward=False):
    return {"kind": kind, "reward": reward}


class BeliefTests(unittest.TestCase):
    def assert_mass_matches_count(self, belief):
        matrix = belief.target_probabilities()
        self.assertTrue(all(0.0 <= p <= 1.0 for row in matrix for p in row))
        self.assertAlmostEqual(sum(map(sum, matrix)), belief.remaining_targets)

    def test_initial_prior_is_flat_with_known_count(self):
        belief = BeliefState(size=3, total_targets=2)
        self.assertEqual(len(belief.candidates), 9)
        self.assertEqual(belief.terrain, {})
        self.assertIsNone(belief.pos)
        self.assertTrue(all(p == 2 / 9 for row in belief.target_probabilities() for p in row))
        self.assert_mass_matches_count(belief)

    def test_empty_cells_walls_and_hazards_are_ruled_out(self):
        belief = BeliefState(3, 2)
        cells = {(0, 0): reading(), (0, 1): reading("wall"), (0, 2): reading("hazard")}
        belief.update(observation(cells))
        self.assertEqual(len(belief.candidates), 6)
        self.assertEqual(belief.terrain[(0, 1)], "wall")
        self.assertEqual(belief.terrain[(0, 2)], "hazard")
        for cell in cells:
            self.assertEqual(belief.target_probability(cell), 0.0)
        self.assertAlmostEqual(belief.target_probability((2, 2)), 2 / 6)
        self.assert_mass_matches_count(belief)

    def test_discovery_and_collection_have_different_effects(self):
        belief = BeliefState(3, 2)
        target = (0, 1)
        belief.update(observation({(0, 0): reading(), target: reading(reward=True)}))
        self.assertEqual(belief.discovered, {target})
        self.assertEqual(belief.known_targets, {target})
        self.assertEqual(belief.undiscovered_targets, 1)
        self.assertEqual(belief.remaining_targets, 2)
        self.assertEqual(belief.target_probability(target), 1.0)
        self.assertAlmostEqual(belief.unseen_probability, 1 / 7)
        self.assert_mass_matches_count(belief)

        probability_before_collection = belief.unseen_probability
        belief.update(observation(pos=target, reward=10.0, score=10.0))
        self.assertEqual(belief.collected, {target})
        self.assertEqual(belief.discovered, {target})
        self.assertEqual(belief.known_targets, set())
        self.assertEqual(belief.undiscovered_targets, 1)
        self.assertEqual(belief.remaining_targets, 1)
        self.assertEqual(belief.target_probability(target), 0.0)
        self.assertEqual(belief.unseen_probability, probability_before_collection)
        self.assert_mass_matches_count(belief)

    def test_discovery_and_collection_in_the_same_observation(self):
        belief = BeliefState(3, 2)
        target = (0, 1)
        belief.update(observation({target: reading(reward=True)}, pos=target, reward=10.0))
        self.assertEqual(belief.discovered, {target})
        self.assertEqual(belief.collected, {target})
        self.assertEqual(belief.undiscovered_targets, 1)
        self.assertEqual(belief.remaining_targets, 1)
        self.assert_mass_matches_count(belief)

    def test_repeated_observations_and_collections_are_idempotent(self):
        belief = BeliefState(3, 2)
        obs = observation({(0, 0): reading(reward=True)}, reward=10.0, score=10.0)
        belief.update(obs)
        saved = deepcopy(belief)
        belief.update(obs)
        self.assertEqual(belief, saved)

    def test_incremental_observations_preserve_earlier_facts(self):
        belief = BeliefState(3, 2)
        belief.update(observation({(0, 0): reading(), (0, 1): reading("wall")}))
        belief.update(observation({(1, 0): reading()}, pos=(1, 0)))
        self.assertEqual(belief.terrain, {(0, 0): "free", (0, 1): "wall", (1, 0): "free"})
        self.assertEqual(len(belief.candidates), 6)

    def test_collection_uses_reward_event_even_when_score_is_negative(self):
        belief = BeliefState(3, 1)
        belief.update(observation({(0, 0): reading(reward=True)}, reward=10.0, score=-4.0))
        self.assertEqual(belief.collected, {(0, 0)})
        self.assertEqual(belief.score, -4.0)
        self.assertEqual(belief.remaining_targets, 0)

    def test_all_targets_discovered_sets_unseen_probability_to_zero(self):
        belief = BeliefState(3, 1)
        belief.update(observation({(0, 1): reading(reward=True)}))
        self.assertEqual(belief.unseen_probability, 0.0)
        self.assertEqual(belief.remaining_targets, 1)
        self.assertEqual(belief.target_probability((0, 1)), 1.0)
        self.assert_mass_matches_count(belief)

    def test_no_candidates_and_zero_targets_do_not_divide_by_zero(self):
        belief = BeliefState(2, 0)
        cells = {(r, c): reading() for r in range(2) for c in range(2)}
        belief.update(observation(cells, done=True))
        self.assertEqual(belief.candidates, set())
        self.assertEqual(belief.unseen_probability, 0.0)
        self.assertTrue(belief.done)
        self.assert_mass_matches_count(belief)

    def test_all_targets_collected_leaves_zero_probability_everywhere(self):
        belief = BeliefState(2, 1)
        belief.update(observation({(0, 0): reading(reward=True)}, reward=10.0, done=True))
        self.assertEqual(belief.remaining_targets, 0)
        self.assertTrue(all(p == 0.0 for row in belief.target_probabilities() for p in row))

    def test_invalid_sizes_and_counts_are_rejected(self):
        for size, count in ((0, 1), (-1, 0), (True, 0), (2.5, 1),
                            (2, -1), (2, 5), (2, 1.5), (2, True)):
            with self.subTest(size=size, count=count), self.assertRaises(ValueError):
                BeliefState(size, count)

    def test_inconsistent_counts_are_rejected_without_partial_updates(self):
        for count, cells in ((0, {(0, 0): reading(reward=True)}),
                             (4, {(0, 0): reading()})):
            belief = BeliefState(2, count)
            saved = deepcopy(belief)
            with self.subTest(count=count), self.assertRaises(ValueError):
                belief.update(observation(cells))
            self.assertEqual(belief, saved)

    def test_contradictions_are_rejected_without_partial_updates(self):
        belief = BeliefState(3, 1)
        belief.update(observation({(0, 0): reading()}))
        saved = deepcopy(belief)
        for conflicting_reading in (reading("wall"), reading(reward=True)):
            with self.subTest(reading=conflicting_reading), self.assertRaises(ValueError):
                belief.update(observation({(1, 0): reading(), (0, 0): conflicting_reading}))
            self.assertEqual(belief, saved)

    def test_invalid_readings_and_unobserved_collection_are_rejected(self):
        for obs in (observation({(0, 0): reading("wall", True)}),
                    observation({(0, 0): reading("hazard", True)}),
                    observation({(0, 0): reading("unknown")}),
                    observation({(0, 0): reading(reward=1)}),
                    observation(reward=10.0)):
            belief = BeliefState(3, 1)
            with self.subTest(obs=obs), self.assertRaises(ValueError):
                belief.update(obs)
            self.assertEqual(belief.terrain, {})

    def test_invalid_coordinates_are_rejected(self):
        belief = BeliefState(3, 1)
        for cell in ((-1, 0), (3, 0), (0,), (True, 0), (0.5, 0), [0, 0]):
            with self.subTest(cell=cell), self.assertRaises(ValueError):
                belief.target_probability(cell)
        with self.assertRaises(ValueError):
            belief.update(observation({(3, 0): reading()}))

    def test_input_and_returned_matrix_do_not_alias_stored_memory(self):
        belief = BeliefState(3, 1)
        obs = observation({(0, 0): reading()})
        belief.update(obs)
        obs["new_cells"][(0, 0)]["kind"] = "wall"
        self.assertEqual(belief.terrain[(0, 0)], "free")
        matrix = belief.target_probabilities()
        matrix[0][0] = 0.9
        self.assertEqual(belief.target_probability((0, 0)), 0.0)

    def test_ten_by_ten_seed_one_initial_observation(self):
        env = GridEnv(generate_map(MapSpec(size=10, n_rewards=6, family="scattered"), 1))
        belief = BeliefState(size=10, total_targets=6)
        belief.update(env.reset())
        self.assertEqual(belief.pos, (4, 4))
        self.assertEqual(belief.time_left, 44.0)
        self.assertEqual(len(belief.terrain), 5)
        self.assertEqual(len(belief.candidates), 95)
        self.assertEqual(belief.discovered, set())
        self.assertAlmostEqual(belief.unseen_probability, 6 / 95)
        self.assert_mass_matches_count(belief)

    def test_seed_one_discovery_then_collection_from_real_observations(self):
        env = GridEnv(generate_map(MapSpec(size=10, n_rewards=6, family="scattered"), 1))
        belief = BeliefState(10, 6)
        belief.update(env.reset())
        for action in ("E", "S"):
            belief.update(env.step(action))
        self.assertIn((6, 5), belief.known_targets)
        self.assertEqual(belief.undiscovered_targets, 5)
        belief.update(env.step("S"))
        self.assertIn((6, 5), belief.collected)
        self.assertNotIn((6, 5), belief.known_targets)
        self.assertEqual(belief.undiscovered_targets, 5)
        self.assertEqual(belief.remaining_targets, 5)
        self.assertEqual(belief.score, 10.0)
        self.assert_mass_matches_count(belief)

    def test_real_observations_across_all_map_families(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                env = GridEnv(generate_map(MapSpec(family=family, n_rewards=6), 1))
                belief = BeliefState(env.size, 6)
                belief.update(env.reset())
                for action in "EESSWWNN":
                    belief.update(env.step(action))
                    self.assertEqual(belief.terrain, {cell: KIND_NAMES[kind] for cell, kind in env.known.items()})
                    self.assertEqual(belief.discovered, env.known_rewards)
                    self.assertEqual(belief.collected, env.collected)
                    self.assertEqual(belief.pos, env.pos)
                    self.assertEqual(belief.time_left, env.time_left)
                    self.assert_mass_matches_count(belief)

    def test_termination_without_new_cells_preserves_map_memory(self):
        env = GridEnv(generate_map(MapSpec(n_rewards=6), 1))
        belief = BeliefState(env.size, 6)
        belief.update(env.reset())
        terrain_before = belief.terrain.copy()
        env.charge_thinking(100_000)
        belief.update(env.step("E"))
        self.assertTrue(belief.done)
        self.assertEqual(belief.time_left, 0.0)
        self.assertEqual(belief.terrain, terrain_before)


if __name__ == "__main__":
    unittest.main()
