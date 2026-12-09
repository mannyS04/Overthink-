"""Observation-only routes and waypoint choices for the greedy rover."""
from dataclasses import dataclass
from heapq import heappop, heappush

from belief import Belief
from gridworld import Cell, Feature, neighbours


@dataclass(frozen=True)
class Route:
    path: tuple[Cell, ...]  # Cells to enter, in order.
    cost: int


@dataclass(frozen=True)
class Waypoint:
    cell: Cell
    sample: bool
    route: Route

    def rank(self):
        return self.route.cost, self.cell


def distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(start: Cell, goal: Cell, observed: dict[Cell, Feature], battery: float) -> Route | None:
    """Find a minimum-weight route that fits the driving budget."""
    def weight(cell):
        return 3 if observed.get(cell) == Feature.HAZARD else 1

    if start == goal:
        # A sample seen under the rover at startup pays on first re-entry.
        if battery < 2:
            return None
        via = min(neighbours(start), key=lambda cell: (weight(cell), cell))
        return Route((via, start), weight(via) + weight(start))

    if distance(start, goal) > battery:
        return None
    initial = (start, 0)
    parent = {initial: None}
    # Keep non-dominated (steps, cost) pairs. A cheap detour can use too many moves.
    labels = {start: {0: 0}}
    queue = [(distance(start, goal), 0, 0, start)]
    while queue:
        _, cost, steps, cell = heappop(queue)
        if labels[cell].get(steps) != cost:
            continue
        if cell == goal:
            path = []
            state = (cell, steps)
            while state != initial:
                path.append(state[0])
                state = parent[state]
            return Route(tuple(reversed(path)), cost)

        for other in neighbours(cell):
            next_steps = steps + 1
            remaining = distance(other, goal)
            if next_steps + remaining > battery:
                continue
            next_cost = cost + weight(other)
            existing = labels.setdefault(other, {})
            if any(s <= next_steps and c <= next_cost for s, c in existing.items()):
                continue
            for s in [s for s, c in existing.items() if s >= next_steps and c >= next_cost]:
                del existing[s]
            existing[next_steps] = next_cost
            parent[other, next_steps] = (cell, steps)
            heappush(queue, (next_cost + remaining, next_cost, next_steps, other))
    return None


def sector(origin: Cell, cell: Cell) -> str:
    dr, dc = cell[0] - origin[0], cell[1] - origin[1]
    if abs(dr) >= abs(dc):
        return "north" if dr < 0 else "south"
    return "west" if dc < 0 else "east"


def candidates(position: Cell, battery: float, belief: Belief, collected: set[Cell]) -> list[Waypoint]:
    frontiers: dict[str, Waypoint] = {}
    samples = []
    # Manhattan distance bounds path cost. Once a group's best routes are
    # known, distant cells cannot displace them, even on a battery-limited map.
    for cell in sorted(belief.observed, key=lambda p: (distance(position, p), p)):
        lower = distance(position, cell), cell
        if lower[0] > battery:
            break
        feature = belief.observed[cell]
        sample = feature == Feature.SAMPLE and cell not in collected
        if sample and len(samples) == 4 and lower >= samples[-1].rank():
            sample = False
        direction = sector(position, cell)
        frontier = ((direction not in frontiers or lower < frontiers[direction].rank())
                    and any(other not in belief.observed for other in neighbours(cell)))
        if not (frontier or sample):
            continue
        route = astar(position, cell, belief.observed, battery)
        if route is None:
            continue
        if sample:
            samples.append(Waypoint(cell, True, route))
            samples.sort(key=Waypoint.rank)
            del samples[4:]
        if frontier:
            waypoint = Waypoint(cell, False, route)
            if direction not in frontiers or waypoint.rank() < frontiers[direction].rank():
                frontiers[direction] = waypoint
    unique = {wp.cell: wp for wp in frontiers.values()}
    unique.update((wp.cell, wp) for wp in samples)
    return sorted(unique.values(), key=lambda wp: wp.cell)


def greedy(choices: list[Waypoint]) -> Waypoint | None:
    return min(choices, key=lambda wp: (not wp.sample, wp.rank()), default=None)
