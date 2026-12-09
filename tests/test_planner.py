import math
import gzip
import json
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from calibrate import run_block
from gridworld import Environment, Feature, SIZE, START, generate_map
from navigation import Route, Waypoint, candidates, greedy
from planner import POLICIES, Planner, Stats, batch_value
from rollout import COLLECTED, FEATURES, Rollouts, index
from simulation import Mission, run_seed


def waypoints(n):
    return [Waypoint((12, i), False, Route(((12, i),), i + 1)) for i in range(n)]


class BatchTests(unittest.TestCase):
    def test_development_logs_price_specific_greedy_affordability(self):
        configs = [("greedy", "0", None), ("greedy", "0.025", None)]
        with TemporaryDirectory() as folder, patch("calibrate.configurations", return_value=configs):
            run_block(Path(folder), 0, 0)
            with gzip.open(next(Path(folder).glob("*.jsonl.gz")), "rt") as stream:
                free, paid = map(json.loads, stream)
        self.assertEqual(free["score"], paid["score"])
        self.assertTrue(all(d["affordable_200"] for d in free["decision_log"]))
        self.assertTrue(any(not d["affordable_200"] for d in paid["decision_log"]))
        for decision in paid["decision_log"]:
            self.assertEqual(decision["affordable_200"], decision["battery_before"] >= 6)

    def test_first_batch_visits_in_row_column_order(self):
        choices = waypoints(4)
        visits = []
        def simulate(w, seed):
            visits.append(w.cell)
            return 0
        best, log = Planner("fixed-20").decide(choices[::-1], 100, simulate)
        self.assertEqual(visits, [w.cell for w in choices] * 5)
        self.assertEqual(best, choices[0])
        self.assertTrue(all(s["visits"] >= 2 for s in log["first_batch"]))

    def test_duplicate_frontier_sample_is_a_sample_target(self):
        rover = Mission(Environment(generate_map(0).terrain, frozenset(), frozenset({(10, 12)})))
        choices = candidates(START, 100, rover.belief, set())
        self.assertEqual(len(choices), len({w.cell for w in choices}))
        self.assertTrue(next(w for w in choices if w.cell == (10, 12)).sample)
        waypoint, log = Planner("fixed-20").decide(choices, 100, None)
        self.assertEqual(waypoint.cell, (10, 12))
        self.assertEqual(log["stop"], "reachable_sample")
        self.assertEqual(log["simulations_bought"], 0)

    def test_all_policies_drive_to_nearest_reachable_sample_without_rollouts(self):
        terrain = generate_map(0).terrain
        nearer, farther = (12, 11), (12, 14)
        for policy in POLICIES:
            with self.subTest(policy=policy), patch("simulation.Rollouts") as rollouts:
                world = Environment(terrain, frozenset(), frozenset({nearer, farther}))
                rover = Mission(world, Planner(policy, price="0.005"))
                rover.battery = 2
                choices = candidates(START, rover.battery, rover.belief, set())
                self.assertGreaterEqual(sum(not w.sample for w in choices), 2)
                result = rover.run()
                decision = result.decision_log[0]
                self.assertTrue(decision["affordable_20"])
                self.assertEqual(decision["waypoint"], nearer)
                self.assertEqual(decision["simulations_bought"], 0)
                self.assertIsNone(decision["first_batch"])
                self.assertEqual(result.planning_battery, 0)
                rollouts.assert_not_called()

    def test_known_unreachable_sample_allows_frontier_rollouts(self):
        world = Environment(generate_map(0).terrain, frozenset(), frozenset({(0, 0)}))
        rover = Mission(world, Planner("fixed-20"))
        rover.belief.observe({(0, 0): Feature.SAMPLE})
        choices = candidates(START, 2, rover.belief, set())
        waypoint, log = rover.planner.decide(choices, 2, lambda wp, seed: 0)
        self.assertFalse(waypoint.sample)
        self.assertEqual(log["simulations_bought"], 20)

    def test_exact_first_and_later_batch_reserve(self):
        planner = Planner("fixed-200", price="0.005")
        choices = waypoints(2)
        for battery, expected in [("1.099999", 0), ("1.10", 20), ("1.199999", 20),
                                  ("1.20", 40), ("1.999999", 180), ("2", 200)]:
            best, log = planner.decide(choices, Decimal(battery), lambda w, s: w.cell[1])
            self.assertEqual(log["simulations_bought"], expected)
            self.assertEqual(log["affordable_20"], expected >= 20)
            self.assertEqual(log["affordable_200"], expected == 200)
            self.assertEqual(best, choices[bool(expected)])
        _, log = planner.decide(choices[:1], 100, None)
        self.assertEqual(log["simulations_bought"], 0)
        self.assertIsNone(log["first_batch_all_zero_variance"])

    def test_variance_and_batch_value(self):
        stat = Stats()
        for v in (0, 2, 4):
            stat.add(v)
        self.assertEqual((stat.mean, stat.variance), (2, 4))
        self.assertAlmostEqual(batch_value(stat, 0), math.sqrt(80 / 69) / math.sqrt(2 * math.pi))
        self.assertGreater(batch_value(stat, 0), batch_value(stat, 1))

    def test_threshold_equality_and_positive_free_batches(self):
        choices = waypoints(3)
        for value, price, count in [(0.5, "0.025", 20), (0.50001, "0.025", 200),
                                    (0, 0, 20), (0.01, 0, 200)]:
            with patch("planner.batch_value", return_value=value):
                _, log = Planner("adaptive", price=price).decide(choices, 100, lambda w, s: 0)
            self.assertEqual(log["simulations_bought"], count)

    def test_all_zero_variance_and_common_fixed_adaptive_prefix(self):
        choices = waypoints(3)
        traces = []
        for policy, n in [("adaptive", 20), ("fixed-20", 20), ("fixed-60", 60), ("fixed-200", 200)]:
            visits = []
            def simulate(w, seed):
                visits.append((w.cell, seed))
                return w.cell[1]
            best, log = Planner(policy).decide(choices, 100, simulate)
            self.assertEqual(log["first_batch_gap"], 1)
            self.assertTrue(log["first_batch_all_zero_variance"])
            self.assertEqual(best, choices[-1])
            self.assertEqual(len(visits), n)
            self.assertTrue(all(cell == choices[0].cell for cell, _ in visits[20:]))
            traces.append(visits)
        for visits in traces:
            self.assertEqual(visits, traces[-1][:len(visits)])

    def test_later_batch_goes_to_candidate_with_highest_value(self):
        counts = [0, 0, 0]
        def simulate(w, seed):
            i = w.cell[1]
            counts[i] += 1
            return (-1)**counts[i] * 10 if i == 1 else 1
        _, log = Planner("fixed-60").decide(waypoints(3), 100, simulate)
        self.assertEqual(counts, [7, 47, 6])
        self.assertGreater(log["first_batch"][1]["variance"], 0)

    def test_episode_metrics_and_planning_charge(self):
        r = run_seed(0, policy="adaptive", price="0.005", planner_seed=4, flat_belief=True)
        bought = sum(d["simulations_bought"] for d in r.decision_log)
        self.assertGreater(bought, 0)
        self.assertAlmostEqual(r.planning_battery, bought * 0.005)
        self.assertAlmostEqual(r.driving_battery + r.battery + r.planning_battery, 100)
        self.assertEqual(r.fraction_observed, r.observed / 625)
        self.assertEqual(r.score, 10*r.samples - 2*r.hazard_entries)
        self.assertEqual(r.decisions, len(r.decision_log))
        for d in r.decision_log:
            self.assertGreaterEqual(d["battery_before"] - 0.005*d["simulations_bought"], 1 - 1e-10)

    def test_real_route_stops_when_only_reserved_move_remains(self):
        world = Environment(generate_map(1).terrain, frozenset(), frozenset())
        rover = Mission(world, Planner("fixed-200", price="0.05"))
        rover.battery = 2
        result = rover.run()
        self.assertEqual((result.driving_battery, result.planning_battery, result.battery), (1, 1, 0))


class RolloutTests(unittest.TestCase):
    def test_posterior_mean_rollout_ignores_rate_concentration(self):
        mission = Mission(generate_map(0))
        waypoint = greedy(candidates(START, 100, mission.belief, set()))
        original = Rollouts(mission.belief, set(), START, 100, False, posterior_mean=True)
        for rate in mission.belief.rates.values():
            rate.alpha *= 20
            rate.beta *= 20
        concentrated = Rollouts(mission.belief, set(), START, 100, False, posterior_mean=True)
        traces = [original(waypoint, seed, trace=True) for seed in (5, 17)]
        self.assertEqual(traces, [concentrated(waypoint, seed, trace=True) for seed in (5, 17)])
        self.assertNotEqual(traces[0][3], traces[1][3])

    def test_midmission_copy_preserves_collections_and_returns_only_new_points(self):
        sample, hazard = (12, 13), (12, 14)
        mission = Mission(Environment(generate_map(0).terrain, frozenset({hazard}),
                                      frozenset({sample})))
        mission.move(sample)
        mission.move(hazard)
        before = mission.belief.observed.copy()
        roll = Rollouts(mission.belief, mission.collected, hazard, 2, False)
        route = Waypoint(hazard, True, Route((sample, hazard), 4))
        score, path, scores, memory = roll(route, 17, trace=True)
        self.assertEqual((score, path, scores), (-2, [sample, hazard], [0, -2]))
        self.assertEqual(memory[index(sample)], COLLECTED)
        self.assertEqual(mission.belief.observed, before)
        self.assertEqual((mission.score, mission.battery, mission.position), (8, 98, hazard))

    def test_hidden_worlds_give_identical_simulation_until_camera_contact(self):
        terrain = generate_map(0).terrain
        snapshots = []
        for hazards, samples in [((), ()), (((12, 15),), ((12, 16),))]:
            rover = Mission(Environment(terrain, frozenset(hazards), frozenset(samples)))
            simulate = Rollouts(rover.belief, rover.collected, START, 100, False)
            waypoint = greedy(candidates(START, 100, rover.belief, set()))
            snapshots.append(simulate(waypoint, 111, trace=True))
            self.assertEqual(len(rover.belief.observed), 13)
            self.assertEqual((rover.moves, rover.score, rover.battery), (0, 0, 100))
        self.assertEqual(snapshots[0], snapshots[1])

    def test_flat_posterior_uses_one_rate_regardless_of_terrain_labels(self):
        a = generate_map(0).terrain
        b = generate_map(1).terrain
        traces = []
        for terrain in (a, b):
            rover = Mission(Environment(terrain, frozenset(), frozenset()), Planner(flat_belief=True))
            roll = Rollouts(rover.belief, set(), START, 100, True)
            wp = greedy(candidates(START, 100, rover.belief, set()))
            traces.append(roll(wp, 5, trace=True))
        self.assertEqual(*traces)

    def test_trace_replays_with_week1_camera_and_greedy(self):
        # Reconstruct imagined truth from the final camera history. Replay from
        # the original decision to check every move, reward, and revealed cell.
        for map_seed in (0, 1, 4):
            original = Mission(generate_map(map_seed))
            for root in candidates(START, 100, original.belief, set()):
                for battery in (3, 100):
                    simulate = Rollouts(original.belief, set(), START, battery, False)
                    score, steps, scores, memory = simulate(root, 123, trace=True)
                    samples = frozenset(divmod(i, SIZE) for i, v in enumerate(memory)
                                        if v in (COLLECTED, FEATURES[Feature.SAMPLE]))
                    hazards = frozenset(divmod(i, SIZE) for i, v in enumerate(memory)
                                        if v == FEATURES[Feature.HAZARD])
                    replay = Mission(Environment(original.belief.terrain, hazards, samples))
                    replay.battery = battery
                    wp = root
                    while wp and replay.moves < 20 and replay.battery >= 1:
                        for i, dest in enumerate(wp.route.path):
                            new = replay.move(dest)
                            self.assertEqual(dest, steps[replay.moves-1])
                            self.assertEqual(replay.score, scores[replay.moves-1])
                            if replay.moves == 20 or replay.battery < 1:
                                break
                            if not wp.sample and Feature.SAMPLE in new.values():
                                break
                            if any(new.get(p) == Feature.HAZARD for p in wp.route.path[i+1:]):
                                break
                        wp = greedy(candidates(replay.position, replay.battery, replay.belief,
                                               replay.collected))
                    self.assertEqual((len(steps), score), (replay.moves, replay.score))
                    self.assertEqual({index(c) for c in replay.belief.observed},
                                     {i for i, v in enumerate(memory) if v})
                    self.assertLessEqual(len(steps), min(20, battery))
