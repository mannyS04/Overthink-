"""Checks for gridworld.py. Run with: python -m unittest -v tests.test_gridworld"""
import unittest
from dataclasses import replace
from itertools import permutations

from gridworld import (FAMILIES, HAZARD, PRACTICE_SEEDS, TEST_SEEDS, WALL, GridEnv, MapSpec,
                       _greedy_order, _near_best_route, _route_costs, generate_map, manhattan, neighbours,
                       walk_steps)

SEEDS = range(200)


def all_maps(**kwargs):
    for family in FAMILIES:
        for seed in SEEDS:
            yield generate_map(MapSpec(family=family, **kwargs), seed)


def custom_map(rows, rewards, clock=100.0):
    """Build a small map by hand: . free, # wall, ~ hazard. The start is (0, 0)."""
    kinds = {".": 0, "#": WALL, "~": HAZARD}
    base = generate_map(MapSpec(), 0)
    return replace(base, size=len(rows), grid=tuple(tuple(kinds[x] for x in r) for r in rows),
                   start=(0, 0), rewards=tuple(rewards), clock=clock)


def sides_of(m, centre):
    return [m.grid[r][c] for r, c in neighbours(m.size, centre)]


class GridworldTests(unittest.TestCase):
    def test_same_seed_same_map(self):
        for family in FAMILIES:
            assert generate_map(MapSpec(family=family), 5) == generate_map(MapSpec(family=family), 5)
            assert generate_map(MapSpec(family=family), 5).grid != generate_map(MapSpec(family=family), 6).grid

    def test_map_rules_hold(self):
        for m in all_maps():
            reach = walk_steps(m.grid, m.start)
            cells = [(r, c) for r in range(m.size) for c in range(m.size)]
            assert all(cell in reach for cell in cells if m.grid[cell[0]][cell[1]] != WALL), "sealed pocket"
            assert m.open_cells == len(reach)
            assert m.grid[m.start[0]][m.start[1]] == 0
            assert m.start not in m.rewards
            assert all(m.grid[r][c] == 0 for r, c in m.rewards), "reward not on a free cell"
            for i, a in enumerate(m.rewards):
                assert all(manhattan(a, b) >= 3 for b in m.rewards[i + 1:]), "rewards too close"
            assert not set(m.rewards) & set(m.empty_rings)
            assert m.detour >= 0

    def test_families_build_what_they_say(self):
        boxed_total = 0
        for seed in SEEDS:
            guarded = generate_map(MapSpec(family="guarded", n_rewards=4), seed)
            boxed = lambda cell: all(k != 0 for k in sides_of(guarded, cell)) and HAZARD in sides_of(guarded, cell)
            assert all(boxed(c) for c in guarded.empty_rings), seed
            boxed_total += sum(boxed(s) for s in guarded.rewards)

            decoy = generate_map(MapSpec(family="decoy", n_rewards=4), seed)
            ringed = lambda cell: all(k == HAZARD for k in sides_of(decoy, cell))
            assert all(ringed(c) for c in decoy.empty_rings), seed
            assert sum(ringed(s) for s in decoy.rewards) >= 2, seed        # the near rewards
            near = [s for s in decoy.rewards if s[0] < decoy.size // 2 and s[1] < decoy.size // 2]
            assert len(near) == 2 and len(decoy.rewards) == 4, seed

            rooms = generate_map(MapSpec(family="rooms"), seed)
            mid = rooms.size // 2
            assert sum(rooms.grid[mid][c] != WALL for c in range(rooms.size)) >= 2
        # Half of the 4 rewards get a box, unless a box would cut off another reward.
        assert boxed_total >= 1.8 * len(SEEDS)

    def test_maps_grow_by_having_more_of_the_same(self):
        for size in (10, 30, 50):
            cells = size * size
            for family in FAMILIES:
                m = generate_map(MapSpec(family=family, size=size), 1)
                assert len(m.rewards) == round(0.06 * cells)
                reach = walk_steps(m.grid, m.start)
                assert all(reward in reach for reward in m.rewards)
                assert all(m.grid[x][y] == WALL or (x, y) in reach for x in range(size) for y in range(size))
                for i, a in enumerate(m.rewards):
                    assert all(manhattan(a, b) >= 3 for b in m.rewards[i + 1:])
                assert m.greedy >= 0 and m.route_steps > 0
            rooms = generate_map(MapSpec(family="rooms", size=size), 1)
            walled_rows = sum(sum(k == WALL for k in row) > size / 2 for row in rooms.grid)
            assert walled_rows == size // 5 - 1
            for family in ("guarded", "decoy"):
                m = generate_map(MapSpec(family=family, size=size), 1)
                assert len(m.empty_rings) >= len(m.rewards) // 4

    def test_near_best_route_is_close_to_the_exact_route(self):
        for family in FAMILIES:
            for seed in range(10):
                m = generate_map(MapSpec(family=family, n_rewards=9), seed)
                tables = {p: _route_costs(m.grid, p) for p in (m.start,) + m.rewards}
                order = _greedy_order(tables, m.start, m.rewards)
                near = _near_best_route(tables, m.start, order)
                assert m.route_steps <= near // 10_000 <= m.route_steps * 1.25

    def test_reward_count_can_vary(self):
        for family in FAMILIES:
            counts = {len(generate_map(MapSpec(family=family, n_rewards=(2, 6)), s).rewards) for s in SEEDS}
            assert counts == {2, 3, 4, 5, 6}, family

    def test_bank_uses_public_cell_count(self):
        for m in all_maps(tightness=0.5):
            assert m.clock == float(-(-m.open_cells // 2))

    def test_practice_and_test_seeds_do_not_overlap(self):
        assert not set(PRACTICE_SEEDS) & set(TEST_SEEDS)

    def test_measures_match_brute_force(self):
        for family in FAMILIES:
            for seed in range(30):
                m = generate_map(MapSpec(family=family), seed)
                tables = {p: _route_costs(m.grid, p) for p in (m.start,) + m.rewards}
                best = float("inf")
                for order in permutations(m.rewards):
                    cur, cost = m.start, 0
                    for s in order:
                        cost += tables[cur][s]
                        cur = s
                    best = min(best, cost)
                assert m.route_steps == best // 10_000 and m.route_hazards == best % 10_000
                assert m.greedy >= 0

    def test_agent_starts_knowing_only_what_it_senses(self):
        m = generate_map(MapSpec(family="guarded"), 3)
        for radius, expected_max in ((0, 1), (1, 5)):
            env = GridEnv(m, sensor_radius=radius)
            assert len(env.known) <= expected_max
            assert all(manhattan(c, m.start) <= radius for c in env.known)
        obs = GridEnv(m).reset()
        assert set(obs) == {"pos", "time_left", "score", "new_cells", "bumped", "reward", "penalty", "done"}
        assert all(manhattan(c, m.start) <= 1 for c in obs["new_cells"])

    def test_sensor_is_perfect_and_limited_to_its_range(self):
        m = custom_map(["...", "...", "..."], [(0, 2)])
        env = GridEnv(m, sensor_radius=0)
        assert not env.known_rewards
        env.step("E")
        assert not env.known_rewards and (0, 2) not in env.known
        env = GridEnv(m, sensor_radius=1)
        obs = env.step("E")
        assert obs["new_cells"][(0, 2)] == {"kind": "free", "reward": True}
        assert env.known_rewards == {(0, 2)} and not env.done

    def test_walking_costs_one_and_hazard_takes_score_not_time(self):
        m = custom_map([".~.", "...", "..."], [(2, 2)], clock=10.0)
        env = GridEnv(m, hazard_penalty=2.0, sensor_radius=0)
        obs = env.step("E")
        assert obs["time_left"] == 9.0 and obs["penalty"] == 2.0 and obs["score"] == -2.0
        obs = env.step("E")
        assert obs["time_left"] == 8.0 and obs["score"] == -2.0
        obs = env.step("W")                                 # every entry is charged
        assert obs["score"] == -4.0

    def test_bumping_a_wall_costs_a_step_and_reveals_it(self):
        m = custom_map([".#.", "...", "..."], [(2, 2)], clock=10.0)
        env = GridEnv(m, sensor_radius=0)
        assert (0, 1) not in env.known
        obs = env.step("E")
        assert obs["bumped"] and obs["pos"] == (0, 0) and obs["time_left"] == 9.0
        assert obs["new_cells"][(0, 1)]["kind"] == "wall" and env.known[(0, 1)] == WALL
        assert env.step("N")["bumped"]                      # the grid edge blocks too

    def test_collecting_is_automatic_and_only_once(self):
        m = custom_map(["...", "...", "..."], [(0, 1), (2, 2)], clock=20.0)
        env = GridEnv(m, reward=10.0)
        assert env.step("E")["reward"] == 10.0
        env.step("W")
        assert env.step("E")["reward"] == 0.0
        assert env.score == 10.0 and not env.done

    def test_episode_ends_when_all_rewards_found(self):
        m = custom_map(["...", "...", "..."], [(0, 1)], clock=20.0)
        env = GridEnv(m)
        assert env.step("E")["done"] and env.end_reason == "all_found"

    def test_bank_drains_from_walking_and_thinking(self):
        m = custom_map(["...", "...", "..."], [(2, 2)], clock=2.0)
        env = GridEnv(m, sim_price=0.01)
        assert env.charge_thinking(100) == 1.0 and env.sims == 100
        assert env.step("E")["done"] and env.end_reason == "clock_empty"
        assert env.time_left == 0.0

    def test_thinking_past_the_end_does_not_crash(self):
        m = custom_map(["...", "...", "..."], [(2, 2)], clock=2.0)
        env = GridEnv(m, sim_price=0.01)
        assert env.charge_thinking(10_000) == 0.0 and env.done
        obs = env.step("E")                                 # nothing changes
        assert obs["pos"] == (0, 0) and obs["done"] and env.walk_steps == 0
        assert env.charge_thinking(5) == 0.0 and env.sims == 10_000

    def test_too_little_time_for_a_step_ends_without_moving(self):
        m = custom_map(["...", "...", "..."], [(2, 2)], clock=2.0)
        env = GridEnv(m, sim_price=0.01)
        env.charge_thinking(150)
        obs = env.step("E")
        assert obs["pos"] == (0, 0) and obs["done"] and env.time_left == 0.0

    def test_log_records_each_step(self):
        m = custom_map([".~.", "...", "..."], [(0, 2)], clock=20.0)
        env = GridEnv(m, sim_price=0.01, sensor_radius=0)
        env.charge_thinking(50)
        env.step("E", budget=50)
        env.step("E", budget=0)
        first, second = env.log
        assert first["sims"] == 50 and first["budget"] == 50 and first["thinking_cost"] == 0.5
        assert first["penalty"] == 2.0 and first["pos"] == (0, 1)
        assert second["sims"] == 0 and second["reward"] == 10.0

    def test_reset_clears_everything(self):
        m = generate_map(MapSpec(), 1)
        env = GridEnv(m)
        env.charge_thinking(10)
        for action in "EESS":
            env.step(action)
        env.reset()
        assert env.pos == m.start and env.time_used == 0 and env.score == 0 and not env.log
        assert env.sims == 0 and not env.collected and len(env.known) <= 5

    def test_bad_inputs_are_refused(self):
        env = GridEnv(generate_map(MapSpec(), 1))
        for bad in (lambda: env.step("collect"), lambda: env.charge_thinking(-1),
                    lambda: generate_map(MapSpec(family="nope"), 1)):
            try:
                bad()
            except ValueError:
                continue
            raise AssertionError("bad input was accepted")


if __name__ == "__main__":
    unittest.main()
