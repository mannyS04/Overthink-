import unittest

from gridworld import Environment, Feature, SIZE, START, Terrain
from navigation import Route, Waypoint, candidates, greedy
from simulation import Mission, run_seed


def mission(*, samples=(), hazards=()):
    terrain = ((Terrain.FLAT,) * SIZE,) * SIZE
    return Mission(Environment(terrain, frozenset(hazards), frozenset(samples)))


class MissionTests(unittest.TestCase):
    def test_collection_and_safe_evidence_survive_revisits(self):
        sample, hazard = (12, 13), (12, 14)
        rover = mission(samples=[sample], hazards=[hazard])
        self.assertEqual(rover.score, 0)
        self.assertEqual(len(rover.belief.observed), 13)
        for dest in (sample, hazard, sample, hazard):
            rover.move(dest)
        self.assertEqual(rover.collected, {sample})
        self.assertEqual((rover.score, rover.hazard_entries), (6, 2))
        self.assertEqual((rover.moves, rover.battery), (4, 96))
        self.assertEqual(rover.belief.observed[sample], Feature.SAMPLE)
        rate = rover.belief.rates[Terrain.FLAT]
        self.assertEqual((rate.alpha, rate.beta), (2, 22))

    def test_start_sample_scores_on_reentry(self):
        rover = mission(samples=[START])
        self.assertEqual(rover.score, 0)
        rover.drive(greedy(candidates(START, rover.battery, rover.belief, rover.collected)))
        self.assertEqual((rover.position, rover.score, rover.moves), (START, 10, 2))

    def test_policy_sees_changed_truth_only_after_camera_contact(self):
        a = mission()
        b = mission(samples=[(13, 14)], hazards=[(12, 15)])

        def choices(rover):
            return candidates(rover.position, rover.battery, rover.belief, rover.collected)

        self.assertEqual(a.belief.observed, b.belief.observed)
        self.assertEqual(choices(a), choices(b))
        for rover in (a, b):
            rover.move((12, 13))
        self.assertFalse(greedy(choices(a)).sample)
        self.assertEqual(greedy(choices(b)).cell, (13, 14))

    def test_new_hazard_on_remaining_path_interrupts_both_target_types(self):
        path = ((12, 13), (12, 14), (12, 15), (12, 16))
        for sample_target in (True, False):
            rover = mission(hazards=[(12, 15)])
            rover.drive(Waypoint(path[-1], sample_target, Route(path, 4)))
            self.assertEqual(rover.position, path[0])
            self.assertEqual(rover.hazard_entries, 0)

    def test_new_sample_interrupts_only_frontier_routes(self):
        path = ((12, 13), (12, 14))
        for sample_target in (True, False):
            rover = mission(samples=[(12, 15)], hazards=[(13, 14)])
            rover.drive(Waypoint(path[-1], sample_target, Route(path, 2)))
            self.assertEqual(rover.position, path[-1] if sample_target else path[0])

    def test_no_event_commits_through_arrival(self):
        path = ((12, 13), (12, 14))
        rover = mission(samples=[(11, 13)], hazards=[(12, 14), (12, 15)])
        rover.drive(Waypoint(path[-1], False, Route(path, 4)))
        self.assertEqual((rover.position, rover.score), (path[-1], -2))

    def test_no_reachable_waypoint_stops_with_battery(self):
        rover = mission()
        rover.battery = 1
        result = rover.run()
        self.assertEqual((result.moves, result.battery, result.decisions), (0, 1, 0))
        self.assertEqual(result.termination, "no reachable candidates")

    def test_seeded_greedy_ledger_and_coverage_bound(self):
        result = run_seed(1)
        self.assertEqual(result, run_seed(1))
        self.assertGreater(result.decisions, 0)
        self.assertEqual(result.battery + result.moves, 100)
        self.assertEqual(result.score, 10 * result.samples - 2 * result.hazard_entries)
        self.assertLessEqual(result.observed, 13 + 5 * result.moves)
        self.assertLessEqual(result.observed, 513)
