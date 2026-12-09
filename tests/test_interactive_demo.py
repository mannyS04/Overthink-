from decimal import Decimal
import tkinter as tk
import unittest
from unittest.mock import patch

from gridworld import START
from interactive_demo import ARCHIVES, ARCHIVE_NAMES, DEFAULT_ARCHIVE, GRID_VIEW, HELD_OUT, PAIR_VIEW
from interactive_demo import Comparison, FROZEN, POLICIES, ReplayArchive, new_runs
from planner import BATCH, Stats, batch_value
from simulation import run_seed

ARCHIVE = ARCHIVES[DEFAULT_ARCHIVE]


class DemoTests(unittest.TestCase):
    def test_demo_matches_headless_decisions_moves_and_battery(self):
        for price in ("0", "0.010"):
            for policy, run in zip(POLICIES, new_runs(0, 0, Decimal(price))):
                with self.subTest(policy=policy, price=price):
                    expected = run_seed(0, policy=policy, planner_seed=0, price=price,
                                        threshold=FROZEN["adaptive_lambda"])
                    records = []
                    m = run.mission
                    self.assertEqual((m.position, m.battery, len(m.belief.observed)), (START, 100, 13))
                    while not run.finished:
                        before = set(m.belief.observed)
                        run.step()
                        if run.phase == "Driving":
                            r, c = m.position
                            visible = {(i, j) for i in range(25) for j in range(25)
                                       if abs(r-i)+abs(c-j) <= 2}
                            self.assertEqual(set(m.belief.observed), before | visible)
                        if run.phase == "Waypoint selected":
                            record = run.record
                            records.append(record)
                            self.assertEqual(run.posterior, run.rates())
                            self.assertEqual([b["bought"] for b in run.trace],
                                             list(range(BATCH, record["simulations_bought"]+1, BATCH)))
                            if not run.trace:
                                continue
                            self.assertIsNone(run.trace[0]["allocation"])
                            for previous, current in zip(run.trace, run.trace[1:]):
                                self.assertEqual(current["allocation"], previous["next_candidate"])
                            # Reconstruct the first marginal VOI from logged sample moments.
                            first = sorted(record["first_batch"], key=lambda s: -s["mean"])
                            values = []
                            for i, s in enumerate(first):
                                n = s["visits"]
                                total = round(n*s["mean"])
                                squares = round(s["variance"]*(n-1) + total**2/n)
                                gap = first[0]["mean"] - (first[1] if i == 0 else s)["mean"]
                                values.append(batch_value(Stats(n, total, squares), gap))
                            self.assertAlmostEqual(run.trace[0]["max_voi"], max(values))
                            if record["stop"] == "threshold":
                                self.assertLessEqual(run.trace[-1]["max_voi"], float(16*BATCH*Decimal(price)))
                    self.assertEqual(records, expected.decision_log)
                    self.assertEqual((m.score, m.moves, float(m.planning_battery), float(m.battery),
                                      len(m.collected), m.hazard_entries, len(m.belief.observed), run.phase),
                                     (expected.score, expected.moves, expected.planning_battery, expected.battery,
                                      expected.samples, expected.hazard_entries, expected.observed, expected.termination))
                    self.assertEqual(len(run.route), expected.moves+1)

    def test_development_maps_only_and_independent_camera_memory(self):
        for seed in (-1, 15, 100000):
            with self.assertRaises(ValueError):
                new_runs(seed, 0, Decimal(0))
        with self.assertRaises(ValueError):
            new_runs(0, 0, Decimal("0.04"))
        a, b = new_runs(14, 11, Decimal("0.025"))
        self.assertEqual(a.mission.belief.observed, b.mission.belief.observed)
        self.assertEqual(a.mission.belief.terrain, b.mission.belief.terrain)
        a.step()
        a.step()
        self.assertEqual(len(b.mission.belief.observed), 13)
        self.assertEqual((b.mission.position, b.mission.battery), (START, 100))


class WindowSmokeTests(unittest.TestCase):
    @unittest.skipUnless((ARCHIVE / "summary.json").is_file(), "Local Week 3 archive required")
    def test_held_out_window_replays_all_seven_rovers(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        app = Comparison(root, 100099, mode=HELD_OUT)
        root.update_idletasks()
        with patch("simulation.Rollouts", side_effect=AssertionError("Replay used new rollouts")):
            self.assertEqual(app.pair, ["fixed-20", "adaptive"])
            self.assertEqual(len(app.panels), 2)
            app.play_button.invoke()
            for side, policy in enumerate(("flat-belief", "posterior-mean")):
                widget = app.policy_selectors[side]
                widget.set(app.policy_labels[policy])
                widget.event_generate("<<ComboboxSelected>>")
            self.assertIsNone(app.timer)
            self.assertTrue(all(r.decisions == 0 for r in app.runs))
            self.assertNotIn(app.policy_selectors[1].get(), app.policy_selectors[0]["values"])
            for price, budget in (("0", "Fixed-200"), ("0.010", "Fixed-20")):
                app.price.set(price)
                app.reset_button.invoke()
                root.update_idletasks()
                self.assertEqual(app.names, [f"Flat Belief ({budget})", f"Posterior Mean ({budget})"])
                app.step_button.invoke()
                self.assertTrue(all("Final batch" in p.batch.get("1.0", "end") for p in app.panels))
                with patch.object(app, "render"):
                    for _ in range(205):
                        if not app.advance():
                            break
                self.assertTrue(all(r.finished for r in app.runs), app.status.cget("text"))
            app.view.set(GRID_VIEW)
            for price, budget in (("0", "Fixed-200"), ("0.010", "Fixed-20")):
                app.price.set(price)
                app.reset_button.invoke()
                root.update_idletasks()
                self.assertEqual(len(app.panels), 7)
                self.assertTrue(all(len(panel.map.find_all()) > 625 for panel in app.panels))
                self.assertIn(budget, app.names[-1])
                self.assertTrue(all(len(r.mission.belief.observed) == 13 for r in app.runs))
                app.play_button.invoke()
                self.assertIsNotNone(app.timer)
                app.play_button.invoke()
                self.assertIsNone(app.timer)
                app.inspect(3)
                self.assertIn("Final batch", app.inspector.get("1.0", "end"))
                # Exercise real controls and avoid redrawing every frame while checking final totals.
                with patch.object(app, "render"):
                    for _ in range(205):
                        if not app.advance():
                            break
                self.assertTrue(all(r.finished for r in app.runs), app.status.cget("text"))
                app.render()
                for panel, run in zip(app.panels, app.runs):
                    self.assertIn(f"Score {run.episode['score']}", panel.metrics.cget("text"))
                    self.assertEqual(run.mission.moves, run.episode["driving_battery"])
                    self.assertEqual(float(run.mission.planning_battery), run.episode["planning_battery"])
                    self.assertEqual(float(run.mission.battery), run.episode["battery"])
            app.view.set(PAIR_VIEW)
            app.reset_button.invoke()
            self.assertEqual([r.episode["policy"] for r in app.runs], ["flat-belief", "posterior-mean"])
        app.mode.set("Development")
        app.change_mode()
        self.assertEqual(len(app.panels), 2)

    @unittest.skipUnless(all((p / "summary.json").is_file() for p in ARCHIVES.values()),
                         "Both local Week 3 archives required")
    def test_switch_archives_and_verify_saved_battery_ledgers(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        app = Comparison(root, 100099, price="0.005", mode=HELD_OUT)
        self.assertEqual(app.archive.directory, ARCHIVE)
        with patch("simulation.Rollouts", side_effect=AssertionError("Replay used new rollouts")):
            for key, seed in (("100", 100099), ("25", 100000)):
                app.archive_selector.set(ARCHIVE_NAMES[key])
                app.archive_selector.event_generate("<<ComboboxSelected>>")
                self.assertEqual(app.archive.directory, ARCHIVES[key])
                self.assertEqual(app.settings, (seed, 0, Decimal("0.005")))
                self.assertEqual(tuple(map(int, app.map_selector["values"])), tuple(app.archive.map_seeds))
                self.assertEqual(tuple(map(int, app.seed_selector["values"])), tuple(app.archive.planner_seeds))
                self.assertEqual(app.price_selector["values"], tuple(app.archive.prices))
                self.assertIn(f"Replay · {ARCHIVE_NAMES[key]}", app.status.cget("text"))
                with patch.object(app, "render"):
                    for _ in range(205):
                        if not app.advance():
                            break
                self.assertTrue(all(run.finished for run in app.runs), app.status.cget("text"))
                for run in app.runs:
                    mission = run.mission
                    actual = mission.score, mission.moves, mission.planning_battery, mission.battery
                    saved = tuple(Decimal(str(run.episode[field])) for field in
                                  ("score", "driving_battery", "planning_battery", "battery"))
                    self.assertEqual(actual, saved)
                    self.assertEqual(sum(actual[1:]), 100)
                if key == "100":
                    self.assertEqual([(r.mission.score, r.mission.moves) for r in app.runs],
                                     [(338, 99), (338, 97)])

    @unittest.skipUnless((ARCHIVE / "summary.json").is_file(), "Local Week 3 archive required")
    def test_archive_mismatch_is_reported_at_decision(self):
        _, runs = ReplayArchive(ARCHIVE).runs(100000, 0, Decimal("0.01"))
        runs[0].episode["decision_log"][0]["battery_before"] = 99
        with self.assertRaisesRegex(ValueError, "decision 1"):
            runs[0].step()

    def test_step_play_pause_reset_and_finish_at_two_prices(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        app = Comparison(root)
        root.update()
        app.map_seed.set("14")
        app.seed.set("11")
        app.reset_button.invoke()
        self.assertEqual(app.settings, (14, 11, Decimal("0.010")))
        app.map_seed.set("2")
        app.seed.set("0")
        for price in ("0", "0.010"):
            app.price.set(price)
            app.reset_button.invoke()
            self.assertEqual(app.settings, (2, 0, Decimal(price)))
            self.assertEqual([r.phase for r in app.runs], ["Initial reading"]*2)
            app.play_button.invoke()
            self.assertIsNotNone(app.timer)
            for panel, run in zip(app.panels, app.runs):
                self.assertTrue(run.trace)
                self.assertIn(f"{run.trace[-1]['max_voi']:.4g}", panel.batch.get("1.0", "end"))
            app.play_button.invoke()
            self.assertIsNone(app.timer)
            app.step_button.invoke()
            self.assertEqual([r.mission.moves for r in app.runs], [1, 1])
            app.reset_button.invoke()
            self.assertEqual([r.mission.moves for r in app.runs], [0, 0])
            for _ in range(205):
                if all(r.finished for r in app.runs):
                    break
                app.step_button.invoke()
                root.update_idletasks()
            self.assertTrue(app.play_button.instate(["disabled"]))
            for policy, panel, run in zip(POLICIES, app.panels, app.runs):
                expected = run_seed(2, policy=policy, price=price, planner_seed=0, threshold=16)
                self.assertEqual(run.mission.score, expected.score)
                self.assertEqual(float(run.mission.planning_battery), expected.planning_battery)
                self.assertEqual(float(run.mission.battery), expected.battery)
                self.assertEqual(run.mission.moves, expected.moves)
                self.assertIn(str(expected.score), panel.metrics.cget("text"))
                self.assertGreater(len(panel.map.find_all()), 625)
                self.assertEqual(panel.phase.cget("text"), expected.termination)
