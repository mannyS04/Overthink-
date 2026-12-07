"""Tk smoke checks with a small deterministic autonomous session.

Run with: python -m unittest -v tests.test_demo_ui
Tests skip if Tk cannot open a display.
"""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import time
import tkinter as tk
import unittest

from demo_ui import DemoApp, _search_progress, _window_size, probability_color


@dataclass
class FakeConfig:
    size: int = 3
    family: str = "scattered"
    seed: int = 1
    n_rewards: int = 1
    sim_price: float = 0.01
    budgets: tuple = (2,)


class FakeEpisode:
    def __init__(self, label, config, budget, finish_at=2):
        self.label = label
        self.config = config
        self.budget = budget
        self.finish_at = finish_at
        self.finished = False
        self.frames = [{
            "label": label, "seed": config.seed, "step": 0, "pos": [0, 0],
            "time_left": 8.0, "initial_battery": 8.0, "score": 0,
            "discovered": [], "collected": [],
            "terrain": [{"cell": [0, 0], "kind": "free"}],
            "probabilities": [[0, 0.125, 0.125], [0.125] * 3, [0.125] * 3],
            "path": [[0, 0]], "movement_energy": 0.0, "planning_energy": 0.0,
            "simulations": 0, "done": False, "end_reason": None, "decision": {},
        }]

    def advance(self):
        time.sleep(0.025)
        frame = deepcopy(self.frames[-1])
        frame["step"] += 1
        step = frame["step"]
        frame["pos"] = [0, step]
        frame["path"].append([0, step])
        frame["movement_energy"] += 1
        frame["planning_energy"] += self.budget * self.config.sim_price
        frame["time_left"] = 8 - frame["movement_energy"] - frame["planning_energy"]
        stats = {"E": {"visits": self.budget, "value": 10.0}}
        frame["decision"] = {
            "action": "E", "simulations": self.budget,
            "action_stats": stats if self.budget else {},
            "progress": [{"simulations": i, "action_stats": {"E": {"visits": i, "value": 10.0}}}
                         for i in range(1, self.budget + 1)],
            "rollout_paths": [[[0, 0], [0, 1], [0, 2]]],
        }
        frame["simulations"] += self.budget
        if step == self.finish_at:
            self.finished = True
            frame.update(done=True, end_reason="all_found", score=10,
                         discovered=[[0, step]], collected=[[0, step]])
            frame["probabilities"] = [[0] * 3 for _ in range(3)]
        self.frames.append(frame)
        return frame


class FakeSession:
    def __init__(self, config):
        self.episodes = [FakeEpisode("Greedy", config, 0)]
        self.episodes += [FakeEpisode(f"MCTS {budget}", config, budget) for budget in config.budgets]

    @property
    def finished(self):
        return all(episode.finished for episode in self.episodes)

    def export(self, path):
        Path(path).write_text(json.dumps([episode.frames for episode in self.episodes]), encoding="utf-8")


class DemoUITests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.root.withdraw()
        self.app = DemoApp(self.root, FakeConfig(), session_factory=FakeSession, autostart=False)
        self.app.speed.set(8)
        self.wait_for(lambda: self.app.initialized)

    def tearDown(self):
        if hasattr(self, "app"):
            self.app.close()

    def wait_for(self, condition, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.root.update()
            if self.app.last_error:
                self.fail(self.app.last_error)
            if condition():
                return
            time.sleep(0.005)
        self.fail("Timed out waiting for autonomous UI state")

    def test_step_then_autonomous_completion_and_render(self):
        self.assertFalse(self.app.running)
        self.assertEqual([frame["step"] for frame in self.app.frames], [0, 0])
        self.app.step()
        self.wait_for(lambda: not self.app.busy and self.app.frames[0]["step"] == 1)
        self.assertFalse(self.app.running)
        self.app.start()
        self.wait_for(lambda: self.app.finished)
        self.assertEqual([frame["score"] for frame in self.app.frames], [10, 10])
        self.app.ghosts.set(True)
        self.app.heatmap.set(False)
        self.app.render_now()
        self.assertTrue(all(canvas.find_all() for canvas in self.app._cards))
        self.assertIn("Comparison complete", self.app.status.get())

    def test_restart_drops_stale_decisions(self):
        self.app.step()
        self.app.seed.set("7")
        self.app.restart()
        self.wait_for(lambda: self.app.initialized)
        self.assertEqual(self.app.config.seed, 7)
        self.assertEqual([frame["seed"] for frame in self.app.frames], [7, 7])
        self.assertEqual([frame["step"] for frame in self.app.frames], [0, 0])
        self.assertFalse(self.app.running)

    def test_export_is_serialized_with_simulation_work(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            self.app.step()
            self.app.export_results(path)
            self.wait_for(lambda: self.app.last_export is not None)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0][-1]["step"], 1)
            self.assertEqual(data[1][-1]["decision"]["simulations"], 2)

    def test_invalid_price_does_not_replace_running_session(self):
        generation = self.app._generation
        self.app.price.set("nan")
        self.app.restart()
        self.assertEqual(self.app._generation, generation)
        self.assertIn("Settings need attention", self.app.status.get())

    def test_completed_agent_keeps_results_without_replaying_old_search(self):
        class UnevenSession(FakeSession):
            def __init__(self, config):
                self.episodes = [FakeEpisode("MCTS early", config, 2, finish_at=1),
                                 FakeEpisode("MCTS later", config, 4, finish_at=2)]

        self.app._session_factory = UnevenSession
        self.app.restart(read_controls=False)
        self.wait_for(lambda: self.app.initialized)
        self.app.step()
        self.wait_for(lambda: not self.app.busy and self.app.frames[0]["done"])
        self.assertTrue(_search_progress(self.app.frames[0]))
        self.app.step()
        self.wait_for(lambda: self.app._pending_frames is not None)
        completed, active = self.app._pending_frames
        self.assertFalse(completed["new_decision"])
        self.assertEqual(completed["decision"]["simulations"], 2)
        self.assertEqual(_search_progress(completed), [])
        self.assertTrue(_search_progress(active))
        self.app.start()
        self.wait_for(lambda: self.app.finished)
        self.assertEqual(self.app.frames[0]["step"], 1)
        self.assertEqual(self.app.frames[1]["step"], 2)

    def test_compact_hud_fits_and_terminal_mcts_is_not_labeled_greedy(self):
        canvas = self.app._cards[0]
        canvas.winfo_width = lambda: 600
        canvas.winfo_height = lambda: 260
        frame = self.app.frames[0]
        frame.update(label="MCTS 50", done=True, end_reason="insufficient_energy",
                     planning_energy=4.5, decision=None)
        self.app._draw_panel(0)
        texts = [canvas.itemcget(item, "text") for item in canvas.find_all()
                 if canvas.type(item) == "text"]
        self.assertIn("Mission ended · no further search", texts)
        self.assertFalse(any("Greedy policy" in text for text in texts))
        frame["decision"] = {"simulations": 50, "action_stats": {
            action: {"visits": 12, "value": 10.5} for action in "NSEW"}}
        self.app._draw_panel(0)
        self.assertLessEqual(canvas.bbox("all")[3], 260)
        texts = [canvas.itemcget(item, "text") for item in canvas.find_all()
                 if canvas.type(item) == "text"]
        self.assertTrue(any("future" in text for text in texts))


class PaletteTests(unittest.TestCase):
    def test_probability_scale_is_bounded(self):
        self.assertEqual(probability_color(-1), probability_color(0))
        self.assertEqual(probability_color(5), probability_color(1))
        self.assertNotEqual(probability_color(0), probability_color(0.1))

    def test_initial_window_fits_dpi_scaled_desktop(self):
        self.assertEqual(_window_size(1536, 864), (1440, 774))
        self.assertEqual(_window_size(1024, 600), (976, 510))


if __name__ == "__main__":
    unittest.main()
