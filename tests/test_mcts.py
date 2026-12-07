"""Focused search checks. Run with: python -m unittest -v tests.test_mcts"""

from copy import deepcopy
import math
import unittest
from unittest.mock import patch

from belief import BeliefState
from mcts import Decision, MCTSPlanner


def observation(cells=None, pos=(1, 1), time_left=20.0, reward=0.0, done=False):
    return {"pos": pos, "time_left": time_left, "score": 0.0,
            "new_cells": cells or {}, "bumped": False, "reward": reward,
            "penalty": 0.0, "done": done}


def reading(kind="free", reward=False):
    return {"kind": kind, "reward": reward}


def initial_belief(time_left=20.0):
    belief = BeliefState(3, 1)
    belief.update(observation({(1, 1): reading(), (0, 1): reading(),
                               (2, 1): reading(), (1, 0): reading(),
                               (1, 2): reading()}, time_left=time_left))
    return belief


class MCTSTests(unittest.TestCase):
    def test_decision_collections_are_per_instance(self):
        first, second = Decision("N"), Decision("S")
        first.progress.append({"simulations": 1})
        self.assertEqual(second.progress, [])

    def test_planner_requires_initial_observation(self):
        with self.assertRaises(ValueError):
            MCTSPlanner(simulations=1).plan(BeliefState(3, 1))

    def test_affordability_reserves_a_move_and_supports_zero_price(self):
        planner = MCTSPlanner(simulations=50, sim_price=0.01)
        self.assertEqual(planner.affordable_simulations(1.025), 2)
        self.assertEqual(planner.affordable_simulations(1.0), 0)
        self.assertEqual(planner.affordable_simulations(0.9), 0)
        self.assertEqual(planner.affordable_simulations(44.0), 50)
        self.assertEqual(MCTSPlanner(simulations=12, sim_price=0).affordable_simulations(1.0), 12)
        for battery in (1.01, 1.3, 2.2, 3.3, 4.01):
            count = planner.affordable_simulations(battery)
            self.assertGreaterEqual(battery - count * planner.sim_price, 1.0)

    def test_only_completed_simulations_are_reported_and_root_visits_match(self):
        belief = initial_belief(1.025)
        decision = MCTSPlanner(simulations=50, sim_price=0.01, seed=3).plan(belief)
        self.assertEqual(decision.simulations, 2)
        self.assertEqual(sum(stat["visits"] for stat in decision.action_stats.values()), 2)
        self.assertEqual(decision.progress[-1]["simulations"], 2)
        self.assertAlmostEqual(decision.progress[-1]["planning_energy"], 0.02)

    def test_obvious_adjacent_target_is_chosen_with_one_move_left(self):
        belief = BeliefState(3, 1)
        belief.update(observation({(1, 1): reading(), (0, 1): reading(),
                                   (2, 1): reading(), (1, 0): reading(),
                                   (1, 2): reading(reward=True)}, time_left=1.5))
        decision = MCTSPlanner(simulations=20, sim_price=0.01, seed=7).plan(belief)
        self.assertEqual(decision.action, "E")
        self.assertEqual(decision.action_stats["E"]["value"], 10.0)
        self.assertEqual(decision.simulations, 20)

    def test_known_wall_is_not_a_search_action(self):
        belief = BeliefState(3, 1)
        belief.update(observation({(1, 1): reading(), (0, 1): reading("wall")}, time_left=3.0))
        decision = MCTSPlanner(simulations=8, max_depth=3, seed=1).plan(belief)
        self.assertNotIn("N", decision.action_stats)
        self.assertNotEqual(decision.action, "N")

    def test_planning_does_not_mutate_real_belief_or_collect_real_targets(self):
        belief = initial_belief()
        saved = deepcopy(belief)
        decision = MCTSPlanner(simulations=12, max_depth=6, seed=8).plan(belief)
        self.assertEqual(belief, saved)
        self.assertEqual(decision.simulations, 12)
        self.assertTrue(decision.rollout_paths)

    def test_equal_seeds_and_observations_produce_equal_decisions(self):
        belief = initial_belief()
        first = MCTSPlanner(simulations=16, max_depth=5, seed=9).plan(belief)
        second = MCTSPlanner(simulations=16, max_depth=5, seed=9).plan(belief)
        self.assertEqual(first, second)

    def test_terminal_insufficient_battery_and_trapped_states_do_not_search(self):
        states = [initial_belief(0.5)]
        terminal = initial_belief()
        terminal.done = True
        states.append(terminal)
        trapped = BeliefState(3, 1)
        trapped.update(observation({(1, 1): reading(), (0, 1): reading("wall"),
                                    (2, 1): reading("wall"), (1, 0): reading("wall"),
                                    (1, 2): reading("wall")}))
        states.append(trapped)
        for belief in states:
            with self.subTest(belief=belief):
                decision = MCTSPlanner(simulations=8).plan(belief)
                self.assertIsNone(decision.action)
                self.assertEqual(decision.simulations, 0)

    def test_zero_affordable_budget_uses_greedy_without_sampling(self):
        belief = initial_belief(1.0)
        planner = MCTSPlanner(simulations=50)
        with patch.object(planner.sampler, "sample", side_effect=AssertionError("must not sample")):
            decision = planner.plan(belief)
        self.assertIsNotNone(decision.action)
        self.assertEqual(decision.simulations, 0)
        self.assertEqual(decision.progress, [])

    def test_zero_price_still_runs_the_configured_simulations(self):
        decision = MCTSPlanner(simulations=7, sim_price=0, max_depth=2).plan(initial_belief(1))
        self.assertEqual(decision.simulations, 7)
        self.assertEqual(decision.progress[-1]["planning_energy"], 0)

    def test_configured_action_subset_is_respected(self):
        decision = MCTSPlanner(simulations=8, max_depth=3, actions=("E", "W")).plan(initial_belief())
        self.assertEqual(set(decision.action_stats), {"E", "W"})
        self.assertIn(decision.action, {"E", "W"})

    def test_future_rollouts_budget_replanning(self):
        # Two decisions use the full one-unit planning budget. The last one-unit
        # reserve supports a third move with zero affordable simulations.
        belief = BeliefState(10, 1)
        cells = {(r, c): reading(reward=(r, c) == (9, 9))
                 for r in range(10) for c in range(10)}
        belief.update(observation(cells, pos=(0, 0), time_left=5.0))
        decision = MCTSPlanner(simulations=1, sim_price=1, max_depth=20,
                               wall_density=0, hazard_density=0, seed=2).plan(belief)
        self.assertEqual(len(decision.rollout_paths[0]) - 1, 3)

    def test_root_worlds_start_after_current_planning_charge(self):
        belief = initial_belief(5.0)
        planner = MCTSPlanner(simulations=4, sim_price=0.1, max_depth=2)
        real_sample = planner.sampler.sample
        sampled_energy = []

        def record_sample(source, rng, time_left=None):
            sampled_energy.append(time_left)
            return real_sample(source, rng, time_left=time_left)

        with patch.object(planner.sampler, "sample", side_effect=record_sample):
            planner.plan(belief)
        self.assertEqual(sampled_energy, [4.6] * 4)

    def test_progress_snapshots_are_actual_bounded_visit_counts(self):
        decision = MCTSPlanner(simulations=80, max_depth=2, sim_price=0).plan(initial_belief())
        counts = [snapshot["simulations"] for snapshot in decision.progress]
        self.assertEqual(counts, sorted(set(counts)))
        self.assertLessEqual(len(counts), 20)
        self.assertEqual(counts[-1], 80)
        for snapshot in decision.progress:
            self.assertEqual(sum(stat["visits"] for stat in snapshot["action_stats"].values()),
                             snapshot["simulations"])

    def test_observation_histories_distinguish_different_sensor_results(self):
        first = observation({(0, 0): reading()}, pos=(0, 1))
        second = observation({(0, 0): reading(reward=True)}, pos=(0, 1))
        self.assertNotEqual(MCTSPlanner._observation_key(first), MCTSPlanner._observation_key(second))

    def test_rollout_policy_only_receives_belief_objects(self):
        from navigation import greedy_action as real_greedy
        received = []

        def checked_policy(belief, **kwargs):
            self.assertIsInstance(belief, BeliefState)
            self.assertFalse(hasattr(belief, "_map"))
            received.append(belief.pos)
            return real_greedy(belief, **kwargs)

        with patch("mcts.greedy_action", side_effect=checked_policy):
            MCTSPlanner(simulations=5, max_depth=4).plan(initial_belief())
        self.assertTrue(received)

    def test_invalid_configuration_is_rejected(self):
        for arguments in ({"simulations": -1}, {"simulations": 1.5},
                          {"max_depth": 0}, {"sim_price": -0.1},
                          {"sim_price": math.nan}, {"reward": 0},
                          {"hazard_penalty": -1}, {"exploration": -1},
                          {"actions": ()}, {"actions": ("N", "N")},
                          {"actions": ("jump",)}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                MCTSPlanner(**arguments)


if __name__ == "__main__":
    unittest.main()
