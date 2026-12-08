"""Checks for the table rover. Run with: python -m unittest -v tests.test_experiment"""

import tempfile
import unittest
from pathlib import Path

from experiment import load, run_all, run_mission, situation
from gridworld import MapSpec, generate_map
from mcts import MCTSPlanner, _ActionNode, _HistoryNode
from simulation import DemoConfig, Episode
from tests.test_mcts import initial_belief, observation, reading
from belief import BeliefState

JOB = dict(rover="x", family="decoy", seed=3, price=0.01, sims=10, planner_seed=0,
           margin=None, charge_future=True)


def never(facts):
    return False


def always(facts):
    return True


def work(job):
    return run_mission(job, never)


def branch(values):
    return _ActionNode(len(values), sum(values), sum(v * v for v in values))


class ExperimentTests(unittest.TestCase):
    def test_never_thinking_is_exactly_the_greedy_rover(self):
        for seed in range(5):
            config = DemoConfig(family="guarded", seed=seed)
            gmap = generate_map(MapSpec(size=10, family="guarded", n_rewards=6, tightness=0.5), seed)
            episode = Episode(gmap, config)
            while not episode.finished:
                episode.advance()
            row = run_mission(dict(JOB, family="guarded", seed=seed), never)
            self.assertEqual((row["score"], row["steps"], row["simulations"]),
                             (episode.env.score, episode.env.walk_steps, 0))

    def test_thinking_is_charged_to_the_real_battery_either_way(self):
        for charge in (True, False):
            row = run_mission(dict(JOB, charge_future=charge), always)
            self.assertAlmostEqual(row["planning_energy"], 0.01 * row["simulations"])
            self.assertEqual(row["simulations"], sum(s["sims"] for s in row["log"]))
            self.assertGreater(row["simulations"], 0)

    def test_turning_off_future_charges_gives_longer_imagined_routes(self):
        belief = BeliefState(10, 1)
        belief.update(observation({(r, c): reading(reward=(r, c) == (9, 9)) for r in range(10)
                                   for c in range(10)}, pos=(0, 0), time_left=5.0))
        lengths = [len(MCTSPlanner(simulations=1, sim_price=1, charge_future=charge).plan(belief)
                       .rollout_paths[0]) - 1 for charge in (True, False)]
        self.assertEqual(lengths, [3, 4])

    def test_switch_margin_needs_a_clear_lead_over_greedy(self):
        belief = initial_belief()
        greedy = MCTSPlanner(simulations=0).plan(belief).action
        other = "S" if greedy != "S" else "N"
        noisy = _HistoryNode(actions={greedy: branch([0, 10, 0]), other: branch([0, 10, 10])})
        clear = _HistoryNode(actions={greedy: branch([0, 1, 0] * 9), other: branch([10, 9, 10] * 9)})
        old, new = MCTSPlanner(), MCTSPlanner(switch_margin=1.0)
        self.assertEqual([old._best_action(noisy, belief), new._best_action(noisy, belief)], [other, greedy])
        self.assertEqual([old._best_action(clear, belief), new._best_action(clear, belief)], [other, other])

    def test_situation_uses_what_is_next_to_the_rover(self):
        belief = BeliefState(3, 1)
        belief.update(observation({(1, 1): reading(), (0, 1): reading("hazard"), (2, 1): reading(),
                                   (1, 0): reading(), (1, 2): reading(reward=True)}, time_left=5.0))
        self.assertEqual(situation(belief, 20.0), {"battery": "low", "target": True, "trap": True, "edge": True})

    def test_a_stopped_run_carries_on_where_it_left_off(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            jobs = [dict(JOB, seed=seed) for seed in range(4)]
            run_all(jobs[:2], work, path, processes=2)
            with path.open("a") as stream:
                stream.write('{"job": {"half a li')
            run_all(jobs, work, path, processes=2)
            self.assertEqual(sorted(row["job"]["seed"] for row in load(path)), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
