"""Mission-level checks for fair comparisons, energy, and result export."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mcts import Decision
from simulation import ComparisonSession, DemoConfig, run_experiments


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.config = DemoConfig(budgets=(2, 5), max_depth=8)

    def test_all_agents_start_with_identical_information_and_energy(self):
        session = ComparisonSession(self.config)
        first = session.episodes[0]
        for episode in session.episodes[1:]:
            self.assertEqual(episode.belief, first.belief)
            self.assertEqual(episode.initial_battery, first.initial_battery)
            self.assertIsNot(episode.env, first.env)
            self.assertIsNot(episode.belief, first.belief)

    def test_complete_runs_conserve_energy_and_score(self):
        session = ComparisonSession(self.config)
        rows = session.run()
        self.assertTrue(session.finished)
        for row in rows:
            self.assertTrue(row["done"])
            self.assertAlmostEqual(row["initial_battery"], row["movement_energy"]
                                   + row["planning_energy"] + row["battery_remaining"])
            self.assertGreaterEqual(row["battery_remaining"], -1e-9)
            self.assertEqual(row["score"], 10 * row["samples_collected"] - 2 * row["hazards"])
            self.assertAlmostEqual(row["planning_energy"], row["simulations"] * self.config.sim_price)
        self.assertEqual(rows[0]["planning_energy"], 0.0)
        self.assertTrue(all(row["simulations"] > 0 for row in rows[1:]))

    def test_planner_only_receives_belief_and_cannot_mutate_real_world(self):
        session = ComparisonSession(self.config)
        episode = session.episodes[1]
        original = episode.planner.plan
        before = (episode.env.pos, episode.env.time_left, episode.env.score,
                  episode.env.collected.copy(), episode.env.known.copy())

        def checked_plan(belief):
            self.assertIs(belief, episode.belief)
            decision = original(belief)
            self.assertEqual(before, (episode.env.pos, episode.env.time_left, episode.env.score,
                                      episode.env.collected, episode.env.known))
            return decision

        with patch.object(episode.planner, "plan", side_effect=checked_plan):
            episode.advance()

    def test_comparison_is_reproducible_except_wall_clock_timing(self):
        a = ComparisonSession(self.config)
        b = ComparisonSession(self.config)
        a.run()
        b.run()
        self.assertEqual([ep.frames for ep in a.episodes], [ep.frames for ep in b.episodes])
        for left, right in zip(a.summaries(), b.summaries()):
            left.pop("planning_seconds")
            right.pop("planning_seconds")
            self.assertEqual(left, right)

    def test_zero_budget_mcts_matches_the_greedy_trajectory(self):
        session = ComparisonSession(replace(self.config, budgets=(0,)))
        rows = session.run()
        self.assertEqual(session.episodes[0].path, session.episodes[1].path)
        self.assertEqual(rows[0]["score"], rows[1]["score"])
        self.assertEqual(rows[1]["planning_energy"], 0.0)

    def test_exported_decisions_count_each_completed_simulation_once(self):
        session = ComparisonSession(self.config)
        session.run()
        for episode in session.episodes:
            counts = [frame["decision"]["simulations"] for frame in episode.frames
                      if frame["decision"] is not None]
            self.assertEqual(sum(counts), episode.env.sims)

    def test_unaffordable_budget_is_capped_and_last_fraction_is_preserved(self):
        config = replace(self.config, tightness=0.03, sim_price=0.7, budgets=(200,))
        session = ComparisonSession(config)
        rows = session.run()
        row = rows[1]
        self.assertAlmostEqual(row["initial_battery"], row["movement_energy"]
                               + row["planning_energy"] + row["battery_remaining"])
        self.assertLess(row["battery_remaining"], 1.0)
        self.assertGreaterEqual(row["battery_remaining"], 0.0)
        self.assertLess(row["simulations"], 200)

    def test_fractional_prices_do_not_prevent_affordable_moves(self):
        config = replace(self.config, sim_price=0.01, budgets=(20,), max_depth=4)
        row = ComparisonSession(config).run()[1]
        self.assertGreater(row["steps"], 0)
        self.assertAlmostEqual(row["initial_battery"], row["movement_energy"]
                               + row["planning_energy"] + row["battery_remaining"])

    def test_invalid_policy_output_fails_before_real_energy_is_charged(self):
        episode = ComparisonSession(self.config).episodes[1]
        for decision in (Decision("N", simulations=100_000), Decision("E", simulations=10),
                         Decision("teleport", simulations=0)):
            before = episode.env.time_left
            with patch.object(episode.planner, "plan", return_value=decision):
                with self.assertRaises(RuntimeError):
                    episode.advance()
            self.assertEqual(episode.env.time_left, before)

    def test_export_contains_actual_trajectories_and_root_search_statistics(self):
        session = ComparisonSession(self.config)
        session.run()
        with tempfile.TemporaryDirectory() as directory:
            path = session.export(Path(directory) / "run.json")
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["map"]["seed"], 1)
        self.assertEqual(len(data["episodes"]), 3)
        for episode in data["episodes"]:
            self.assertTrue(episode["frames"][-1]["done"])
            self.assertGreater(len(episode["frames"]), 1)
        decision = data["episodes"][1]["frames"][1]["decision"]
        self.assertEqual(sum(stats["visits"] for stats in decision["action_stats"].values()),
                         decision["simulations"])

    def test_paired_experiments_export_raw_results_and_variability(self):
        config = replace(self.config, budgets=(1,), max_depth=3)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trials.csv"
            rows, groups = run_experiments(config, ["scattered"], [0, 1], [0.0, 0.03], output)
            self.assertTrue(output.exists())
            self.assertTrue(output.with_name("trials_summary.json").exists())
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(groups), 4)
        self.assertTrue(all(group["trials"] == 2 for group in groups))
        self.assertTrue(all("score_gain_stddev" in group for group in groups))

    def test_config_rejects_invalid_energy_budgets_and_actions(self):
        for kwargs in ({"sim_price": -1}, {"sim_price": float("nan")},
                       {"budgets": (2, 2)}, {"budgets": (-1,)}, {"budgets": ()},
                       {"actions": ("jump",)}, {"max_depth": 0}, {"n_rewards": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DemoConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
