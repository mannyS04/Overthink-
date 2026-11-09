"""Map generator and environment for the planning-vs-acting study.

The agent searches a grid for hidden rewards. Walls and hazards are hidden too.
Everything the agent is allowed to know comes back from GridEnv.reset(), step()
and the GridEnv.known / known_rewards records. GridMap holds the truth, so agent
code must never read it.

Time is a bank of made-up units. Walking costs 1 per step and thinking costs a
price per simulation. The episode ends when the bank is empty or every reward has
been found.
"""
import heapq
import math
import random
from collections import deque
from dataclasses import dataclass

FREE, WALL, HAZARD = 0, 1, 2
KIND_NAMES = {FREE: "free", WALL: "wall", HAZARD: "hazard"}
MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
FAMILIES = ("scattered", "rooms", "guarded", "decoy")

# Keep these two apart: practice maps build the learned table, test maps score it.
PRACTICE_SEEDS = range(0, 1000)
TEST_SEEDS = range(100_000, 100_200)

# Route costs pack (steps, hazards) into one integer, so routes are compared by
# steps first and hazards second.
_STEP = 10_000
_MAX_EXACT_REWARDS = 10


@dataclass(frozen=True)
class MapSpec:
    size: int = 10              # grid is size x size
    family: str = "scattered"
    n_rewards: object = None    # None uses reward_density; or a number; or (low, high) by seed
    reward_density: float = 0.06  # rewards per cell, so 6 on 10x10 and 150 on 50x50
    room_size: int = 5          # rooms stay this size; bigger grids get more of them
    wall_density: float = 0.12
    hazard_density: float = 0.05
    min_reward_gap: int = 3     # smallest Manhattan distance between rewards
    tightness: float = 0.5      # bank = tightness * reachable cells
    start: object = None        # (row, col); None means near the centre


@dataclass(frozen=True)
class GridMap:
    size: int
    grid: tuple                 # grid[r][c] is FREE, WALL or HAZARD
    start: tuple
    rewards: tuple              # HIDDEN from the agent
    empty_rings: tuple          # ring centres with no reward inside, for display
    clock: float                # the bank of time units
    open_cells: int             # cells the agent can stand on
    detour: float               # real walk / no-walls walk - 1, averaged over pairs
    greedy: float               # nearest-first route / best route - 1
    route_steps: int            # steps on the best route (near-best above 10 rewards)
    route_hazards: int          # hazards entered on that route
    family: str
    seed: int


# ---------------------------------------------------------------- helpers
def in_bounds(n, r, c):
    return 0 <= r < n and 0 <= c < n


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbours(n, cell):
    r, c = cell
    return [(r + dr, c + dc) for dr, dc in MOVES.values() if in_bounds(n, r + dr, c + dc)]


def walk_steps(grid, src):
    """Fewest steps from src to every cell it can reach."""
    n = len(grid)
    dist = {src: 0}
    queue = deque([src])
    while queue:
        cell = queue.popleft()
        for nb in neighbours(n, cell):
            if nb not in dist and grid[nb[0]][nb[1]] != WALL:
                dist[nb] = dist[cell] + 1
                queue.append(nb)
    return dist


def _route_costs(grid, src):
    """Cheapest (steps, then hazards entered) from src to every reachable cell."""
    n = len(grid)
    best = {src: 0}
    heap = [(0, src)]
    while heap:
        cost, cell = heapq.heappop(heap)
        if cost > best[cell]:
            continue
        for nb in neighbours(n, cell):
            kind = grid[nb[0]][nb[1]]
            if kind == WALL:
                continue
            new = cost + _STEP + (1 if kind == HAZARD else 0)
            if new < best.get(nb, math.inf):
                best[nb] = new
                heapq.heappush(heap, (new, nb))
    return best


# ---------------------------------------------------------------- layout
# Maps grow by having more of the same, not by stretching: rewards and rings keep
# the same density, rooms keep the same size, and wall lines grow with the grid so
# that walls still cost long walks a similar share of extra steps.
def _scatter_lines(rng, grid, density, kind, protected):
    """Fill about `density` of the grid with straight lines of `kind`."""
    n = len(grid)
    target = round(density * n * n)
    longest = max(1, math.ceil(n / 5))
    placed = tries = 0
    while placed < target and tries < 50 * n * n:
        tries += 1
        r, c = rng.randrange(n), rng.randrange(n)
        dr, dc = rng.choice(((0, 1), (1, 0)))
        for i in range(rng.randint(1, longest)):
            cell = (r + i * dr, c + i * dc)
            if in_bounds(n, *cell) and cell not in protected and grid[cell[0]][cell[1]] == FREE:
                grid[cell[0]][cell[1]] = kind
                placed += 1


def _seal_pockets(grid, start):
    """Turn cells nobody can reach into walls."""
    reach = walk_steps(grid, start)
    n = len(grid)
    for r in range(n):
        for c in range(n):
            if (r, c) not in reach:
                grid[r][c] = WALL


def _pick_cells(rng, grid, k, gap, avoid, taken=(), region=None):
    """Pick k free cells, `gap` apart from each other and from `taken`,
    and at least 2 from `avoid`. Returns None if they do not fit."""
    if k == 0:
        return []
    n = len(grid)
    cells = [(r, c) for r in range(n) for c in range(n)
             if grid[r][c] == FREE and (region is None or region(r, c))]
    rng.shuffle(cells)
    chosen = []
    for cell in cells:
        if all(manhattan(cell, x) >= gap for x in list(taken) + chosen) \
                and all(manhattan(cell, x) >= 2 for x in avoid):
            chosen.append(cell)
            if len(chosen) == k:
                return chosen
    return None


def _box_in(rng, grid, centre, start, rewards):
    """Walls on all sides but one, and the one way in is a hazard.
    Skips the box and returns False if it would cut off a reward."""
    sides = neighbours(len(grid), centre)
    before = [grid[r][c] for r, c in sides]
    opening = rng.choice(sides)
    for r, c in sides:
        grid[r][c] = HAZARD if (r, c) == opening else WALL
    reach = walk_steps(grid, start)
    if all(s in reach for s in rewards):
        return True
    for (r, c), kind in zip(sides, before):
        grid[r][c] = kind
    return False


def _ring(grid, centre):
    """Hazards on all sides."""
    for r, c in neighbours(len(grid), centre):
        grid[r][c] = HAZARD


def _build_scattered(rng, spec, k, start):
    grid = [[FREE] * spec.size for _ in range(spec.size)]
    _scatter_lines(rng, grid, spec.wall_density, WALL, {start})
    _scatter_lines(rng, grid, spec.hazard_density, HAZARD, {start})
    _seal_pockets(grid, start)
    return grid, _pick_cells(rng, grid, k, spec.min_reward_gap, {start}), []


def _build_rooms(rng, spec, k, start):
    n = spec.size
    grid = [[FREE] * n for _ in range(n)]
    lines = list(range(spec.room_size, n - 1, spec.room_size))
    for line in lines:
        for i in range(n):
            grid[line][i] = WALL
            grid[i][line] = WALL
    edges = [-1] + lines + [n]
    for line in lines:                          # one doorway per wall segment
        for low, high in zip(edges, edges[1:]):
            grid[line][rng.randrange(low + 1, high)] = FREE
            grid[rng.randrange(low + 1, high)][line] = FREE
    grid[start[0]][start[1]] = FREE
    for r, c in neighbours(n, start):           # never start walled in
        grid[r][c] = FREE
    _scatter_lines(rng, grid, spec.hazard_density, HAZARD, {start})
    _seal_pockets(grid, start)
    return grid, _pick_cells(rng, grid, k, spec.min_reward_gap, {start}), []


def _build_guarded(rng, spec, k, start):
    grid = [[FREE] * spec.size for _ in range(spec.size)]
    _scatter_lines(rng, grid, spec.wall_density / 2, WALL, {start})
    _seal_pockets(grid, start)
    n_boxed = (k + 1) // 2
    cells = _pick_cells(rng, grid, k + n_boxed, spec.min_reward_gap, {start})
    if cells is None:
        return grid, None, []
    rewards, empties = cells[:k], cells[k:]
    for centre in rewards[:n_boxed]:
        _box_in(rng, grid, centre, start, rewards)
    empties = [c for c in empties if _box_in(rng, grid, c, start, rewards)]
    return grid, rewards, empties


def _tiles(n):
    """Split the grid into squares of about 10 x 10."""
    count = max(1, round(n / 10))
    edges = [i * n // count for i in range(count + 1)]
    return [(edges[i], edges[i + 1], edges[j], edges[j + 1])
            for i in range(count) for j in range(count)]


def _build_decoy(rng, spec, k, start):
    """Every tile has ringed rewards in one quarter and clear rewards in the opposite
    quarter. The tile holding the start has its ringed quarter on the start's side."""
    n = spec.size
    grid = [[FREE] * n for _ in range(n)]
    _scatter_lines(rng, grid, spec.wall_density / 2, WALL, {start})
    _seal_pockets(grid, start)
    tiles = _tiles(n)
    shares = [k // len(tiles)] * len(tiles)
    for i in rng.sample(range(len(tiles)), k % len(tiles)):
        shares[i] += 1

    ringed, clear, empties = [], [], []
    for (top, bottom, left, right), share in zip(tiles, shares):
        mid_r, mid_c = (top + bottom) // 2, (left + right) // 2
        if top <= start[0] < bottom and left <= start[1] < right:
            upper, leftward = start[0] < mid_r, start[1] < mid_c
        else:
            upper, leftward = rng.random() < 0.5, rng.random() < 0.5

        def quarter(up, lft):
            rows = (top, mid_r) if up else (mid_r, bottom)
            cols = (left, mid_c) if lft else (mid_c, right)
            return lambda r, c: rows[0] <= r < rows[1] and cols[0] <= c < cols[1]

        taken = ringed + clear + empties
        near = _pick_cells(rng, grid, share // 2, spec.min_reward_gap, {start}, taken, quarter(upper, leftward))
        if near is None:
            return grid, None, []
        far = _pick_cells(rng, grid, share - share // 2, spec.min_reward_gap, {start}, taken + near,
                          quarter(not upper, not leftward))
        if far is None:
            return grid, None, []
        in_far_quarter = quarter(not upper, not leftward)
        in_tile_not_far = lambda r, c: (top <= r < bottom and left <= c < right
                                        and not in_far_quarter(r, c))
        decoys = []                             # as many as fit, up to share // 2
        for count in range(share // 2, 0, -1):
            decoys = _pick_cells(rng, grid, count, spec.min_reward_gap, {start}, taken + near + far,
                                 in_tile_not_far)
            if decoys is not None:
                break
        ringed += near
        clear += far
        empties += decoys or []
    for centre in ringed + empties:
        _ring(grid, centre)
    return grid, ringed + clear, empties


_BUILDERS = {"scattered": _build_scattered, "rooms": _build_rooms,
             "guarded": _build_guarded, "decoy": _build_decoy}


# ---------------------------------------------------------------- measures
def _best_route(tables, start, rewards):
    """Exact cheapest route from start through all rewards (no return)."""
    k = len(rewards)
    full = (1 << k) - 1
    dp = [[math.inf] * k for _ in range(1 << k)]
    for j in range(k):
        dp[1 << j][j] = tables[start][rewards[j]]
    for mask in range(1, full + 1):
        for j in range(k):
            cost = dp[mask][j]
            if cost == math.inf:
                continue
            for nxt in range(k):
                if not mask >> nxt & 1:
                    new = cost + tables[rewards[j]][rewards[nxt]]
                    if new < dp[mask | 1 << nxt][nxt]:
                        dp[mask | 1 << nxt][nxt] = new
    return min(dp[full])


def _greedy_order(tables, start, rewards):
    """Visit order that always walks to the closest remaining reward."""
    cur, order, left = start, [], list(rewards)
    while left:
        nxt = min(left, key=lambda s: tables[cur][s])
        order.append(nxt)
        cur = nxt
        left.remove(nxt)
    return order


def _route_cost(tables, start, order):
    total, cur = 0, start
    for cell in order:
        total += tables[cur][cell]
        cur = cell
    return total


def _near_best_route(tables, start, order):
    """Improve a visit order by reversing stretches of it (2-opt) until nothing helps.
    Used when there are too many rewards to find the exact best route."""
    path = [start] + list(order)
    steps = {a: {b: tables[a][b] // _STEP for b in path} for a in path}
    improved, passes = True, 0
    while improved and passes < 50:
        improved = False
        passes += 1
        for i in range(1, len(path) - 1):
            for j in range(i + 1, len(path)):
                before, first, last = path[i - 1], path[i], path[j]
                after = path[j + 1] if j + 1 < len(path) else None
                change = steps[before][last] - steps[before][first]
                if after is not None:
                    change += steps[first][after] - steps[last][after]
                if change < 0:
                    path[i:j + 1] = reversed(path[i:j + 1])
                    improved = True
    return _route_cost(tables, start, path[1:])


def _detour(tables, start, rewards):
    """How much longer walls make the walks. 0 means no longer, 0.7 means 70% longer."""
    pts = [start] + list(rewards)
    extras = [tables[p][q] // _STEP / manhattan(p, q) - 1
              for i, p in enumerate(pts) for q in pts[i + 1:]]
    return sum(extras) / len(extras) if extras else 0.0


# ---------------------------------------------------------------- generator
def generate_map(spec, seed, max_tries=500):
    """Same spec and seed always give the same map."""
    if spec.family not in _BUILDERS:
        raise ValueError(f"unknown family: {spec.family}")
    rng = random.Random(f"{spec.family}:{seed}")
    n = spec.size
    start = spec.start if spec.start is not None else (n // 2 - 1, n // 2 - 1)
    if spec.n_rewards is None:
        k = max(1, round(spec.reward_density * n * n))
    elif isinstance(spec.n_rewards, int):
        k = spec.n_rewards
    else:
        k = rng.randint(*spec.n_rewards)

    for _ in range(max_tries):
        grid, rewards, empties = _BUILDERS[spec.family](rng, spec, k, start)
        if rewards is None:
            continue
        reach = walk_steps(grid, start)
        if all(s in reach for s in rewards):
            _seal_pockets(grid, start)
            break
    else:
        raise RuntimeError("no valid map found; lower the density, spacing or reward count")

    tables = {p: _route_costs(grid, p) for p in [start] + rewards}
    order = _greedy_order(tables, start, rewards)
    greedy_cost = _route_cost(tables, start, order)
    if len(rewards) <= _MAX_EXACT_REWARDS:
        best = _best_route(tables, start, rewards)
    else:
        best = _near_best_route(tables, start, order)
    route_steps, route_hazards = best // _STEP, best % _STEP

    open_cells = len(reach)
    return GridMap(
        size=n, grid=tuple(tuple(row) for row in grid), start=start, rewards=tuple(rewards),
        empty_rings=tuple(c for c in empties if grid[c[0]][c[1]] != WALL),
        clock=float(math.ceil(spec.tightness * open_cells)), open_cells=open_cells,
        detour=_detour(tables, start, rewards), greedy=(greedy_cost // _STEP) / route_steps - 1,
        route_steps=route_steps, route_hazards=route_hazards,
        family=spec.family, seed=seed,
    )


# ---------------------------------------------------------------- environment
class GridEnv:
    """The real world. Agents use step(), charge_thinking() and the returned
    observations. `known` and `known_rewards` hold only what has been sensed."""

    def __init__(self, gmap, reward=10.0, hazard_penalty=2.0, sim_price=0.01, sensor_radius=1):
        self._map = gmap
        self.reward = reward
        self.hazard_penalty = hazard_penalty
        self.sim_price = sim_price
        self.sensor_radius = sensor_radius
        self.reset()

    def reset(self):
        self.pos = self._map.start
        self.time_used = 0.0
        self.walk_steps = 0
        self.sims = 0
        self.score = 0.0
        self.hazards_entered = 0
        self.collected = set()
        self.known = {}                 # cell -> FREE, WALL or HAZARD
        self.known_rewards = set()
        self.done = False
        self.end_reason = None
        self.log = []
        self._pending_sims = 0
        new_cells = self._sense()
        return self._obs(new_cells=new_cells)

    @property
    def size(self):
        return self._map.size

    @property
    def time_left(self):
        return self._map.clock - self.time_used

    def charge_thinking(self, n_sims):
        """Take the price of n_sims simulations from the bank. Returns time left."""
        if n_sims < 0:
            raise ValueError("n_sims must not be negative")
        if self.done:
            return self.time_left
        self.sims += n_sims
        self._pending_sims += n_sims
        self.time_used = min(self._map.clock, self.time_used + n_sims * self.sim_price)
        if self.time_left <= 0:
            self._finish("clock_empty")
            self._write_log(None, 0, 0.0, 0.0, None)
        return self.time_left

    def step(self, action, budget=None):
        """Move N, S, E or W. Once the episode is over this changes nothing."""
        if action not in MOVES:
            raise ValueError(f"unknown action: {action}")
        if self.done:
            return self._obs()
        if self.time_left < 1:                  # not enough left for one step
            self.time_used = self._map.clock
            self._finish("clock_empty")
            self._write_log(action, 0, 0.0, 0.0, budget)
            return self._obs()

        dr, dc = MOVES[action]
        target = (self.pos[0] + dr, self.pos[1] + dc)
        grid = self._map.grid
        blocked = not in_bounds(self.size, *target) or grid[target[0]][target[1]] == WALL
        new_cells = {}
        reward = penalty = 0.0

        self.time_used += 1
        self.walk_steps += 1
        if blocked:
            if in_bounds(self.size, *target) and target not in self.known:
                self.known[target] = WALL       # bumping into a wall reveals it
                new_cells[target] = {"kind": "wall", "reward": False}
        else:
            self.pos = target
            if grid[target[0]][target[1]] == HAZARD:
                penalty = self.hazard_penalty
                self.hazards_entered += 1
            if target in self._map.rewards and target not in self.collected:
                self.collected.add(target)      # stepping on a reward collects it
                reward = self.reward
            self.score += reward - penalty
            new_cells.update(self._sense())

        if len(self.collected) == len(self._map.rewards):
            self._finish("all_found")
        elif self.time_left <= 0:
            self._finish("clock_empty")
        self._write_log(action, 1, reward, penalty, budget)
        return self._obs(new_cells=new_cells, bumped=blocked, reward=reward, penalty=penalty)

    def _sense(self):
        """The sensor is perfect: every cell in range is known for sure."""
        new_cells = {}
        rad = self.sensor_radius
        for dr in range(-rad, rad + 1):
            for dc in range(-rad + abs(dr), rad - abs(dr) + 1):
                cell = (self.pos[0] + dr, self.pos[1] + dc)
                if not in_bounds(self.size, *cell) or cell in self.known:
                    continue
                kind = self._map.grid[cell[0]][cell[1]]
                has_reward = cell in self._map.rewards
                self.known[cell] = kind
                if has_reward:
                    self.known_rewards.add(cell)
                new_cells[cell] = {"kind": KIND_NAMES[kind], "reward": has_reward}
        return new_cells

    def _finish(self, reason):
        self.done = True
        self.end_reason = reason

    def _write_log(self, action, walk_cost, reward, penalty, budget):
        self.log.append({
            "step": self.walk_steps, "action": action, "pos": self.pos, "walk_cost": walk_cost,
            "budget": budget, "sims": self._pending_sims,
            "thinking_cost": self._pending_sims * self.sim_price, "time_left": self.time_left,
            "reward": reward, "penalty": penalty, "score": self.score,
        })
        self._pending_sims = 0

    def _obs(self, new_cells=None, bumped=False, reward=0.0, penalty=0.0):
        return {"pos": self.pos, "time_left": self.time_left, "score": self.score,
                "new_cells": new_cells or {}, "bumped": bumped, "reward": reward,
                "penalty": penalty, "done": self.done}
