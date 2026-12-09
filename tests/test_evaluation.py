"""Week 3 checks on development and synthetic states."""
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from decision_audit import audit_decision, finish_branch, first_batch_choice, replay_policy
from evaluate import (EXPANDED, EXPANDED_OUTPUT, FRESH, HELD_OUT, greedy_log,
                      load_settings, prepare_expanded_output, verify_episode)
from gridworld import Environment, generate_map
from navigation import candidates
from planner import Planner
from simulation import Mission, run_seed


def empty_mission():
    return Mission(Environment(generate_map(0).terrain, frozenset(), frozenset()))


class EvaluationTests(unittest.TestCase):
    def test_expanded_split_excludes_development_and_reuses_only_original_test_seeds(self):
        frozen = load_settings(EXPANDED)
        self.assertEqual(EXPANDED, tuple(range(100_000, 100_100)))
        self.assertEqual(EXPANDED, HELD_OUT + FRESH)
        self.assertEqual(len(FRESH), 75)
        with self.assertRaisesRegex(ValueError, "overlap"):
            load_settings(EXPANDED + (frozen["development_map_seeds"][0],))

    def test_expanded_output_requires_fresh_seeds_and_rejects_different_runs(self):
        with TemporaryDirectory() as directory:
            results = Path(directory).resolve()
            original = results / "week3"
            original.mkdir()
            (original / "summary.json").write_text(json.dumps({"map_seeds": HELD_OUT}))
            destination = results / EXPANDED_OUTPUT.name
            with self.assertRaisesRegex(ValueError, "must write"):
                prepare_expanded_output(original, "one", results=results)
            existing = original / "map-100099.json.gz"
            existing.touch()
            with self.assertRaisesRegex(ValueError, "already appear"):
                prepare_expanded_output(destination, "one", results=results)
            self.assertFalse(destination.exists())
            existing.unlink()
            prepare_expanded_output(destination, "one", results=results)
            prepare_expanded_output(destination, "one", results=results)
            with self.assertRaisesRegex(ValueError, "different run"):
                prepare_expanded_output(destination, "two", results=results)

    def test_frozen_settings_and_episode_ledgers(self):
        settings = load_settings()
        for price in settings["fixed_budget_by_price"]:
            with self.subTest(price=price):
                result = run_seed(0, policy="adaptive", price=price, planner_seed=2,
                                  threshold=settings["adaptive_lambda"])
                verify_episode(result, Decimal(price))
                self.assertGreater(sum(r["simulations_bought"] for r in result.decision_log), 0)

    def test_branch_reserves_one_real_move(self):
        mission = empty_mission()
        # Reconstruct a valid ledger near the end of a mission.
        mission.moves = 98
        mission.battery = Decimal(2)
        waypoint = candidates(mission.position, mission.battery, mission.belief, set())[0]
        branch = finish_branch(mission, waypoint, Decimal(".05"), 20)
        self.assertEqual(branch["battery_after_planning"], 1)
        self.assertEqual(branch["driving_battery"], 99)
        self.assertEqual(branch["remaining_battery"], 0)
        self.assertEqual(mission.battery, 2)
        with self.assertRaisesRegex(ValueError, "reserve|one real move"):
            finish_branch(mission, waypoint, Decimal(".051"), 20)

    def test_replay_reproduces_fixed_20_and_checks_adaptive_prefix(self):
        mission = empty_mission()
        choices = candidates(mission.position, mission.battery, mission.belief, set())
        tape = []
        visits = {}

        def simulate(waypoint, seed):
            cell = waypoint.cell
            visits[cell] = visits.get(cell, 0) + 1
            score = 30 if visits[cell] % 2 else -30
            tape.append((cell, seed, score))
            return score

        _, fixed = Planner("fixed-200", planner_seed=123).decide(choices, 100, simulate)
        first, log20 = replay_policy(choices, 100, tape, "fixed-20", 0, 123, 16)
        _, adaptive = replay_policy(choices, 100, tape, "adaptive", 0, 123, 16)
        self.assertEqual(first.cell, first_batch_choice(tape))
        self.assertEqual(fixed["first_batch"], log20["first_batch"])
        self.assertEqual(fixed["first_batch"], adaptive["first_batch"])
        self.assertGreater(adaptive["simulations_bought"], 20)
        with self.assertRaisesRegex(ValueError, "allocation or seed"):
            replay_policy(choices, 100, tape, "adaptive", 0, 124, 16)

    def test_unchanged_zero_price_branches_match_and_state_stays_intact(self):
        mission = empty_mission()
        choices = candidates(mission.position, mission.battery, mission.belief, set())
        before = mission.belief.observed.copy()
        with patch("decision_audit.Rollouts", return_value=lambda waypoint, seed: 0):
            rows, trace = audit_decision(mission, choices, 0, 0, 3, ("0", ".025"), 16, trace=True)
        free, paid = rows
        self.assertFalse(free["flipped"])
        self.assertEqual(free["score_20"], free["score_200"])
        self.assertEqual(free["score_difference"], 0)
        self.assertEqual(free["adaptive_simulations"], 20)
        self.assertEqual((paid["cost_20"], paid["cost_200"]), (0.5, 5))
        self.assertEqual(len(trace["simulation_sequence"]), 200)
        self.assertEqual(mission.belief.observed, before)
        self.assertEqual(mission.battery, 100)

    def test_greedy_reuses_trajectory_with_price_specific_affordability(self):
        result = run_seed(0)
        free = greedy_log(result, Decimal(0))
        paid = greedy_log(result, Decimal(".025"))
        self.assertEqual([r["waypoint"] for r in free], [r["waypoint"] for r in paid])
        self.assertTrue(all(r["affordable_200"] for r in free))
        self.assertTrue(any(not r["affordable_200"] for r in paid))
