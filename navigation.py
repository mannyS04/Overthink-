"""Observation-only navigation using the simulator's provisional move commands."""

import heapq

from gridworld import MOVES


def available_actions(belief, actions=tuple(MOVES)):
    """Filter out map edges and observed walls, without inspecting unseen cells."""
    if belief.pos is None or belief.done:
        return []
    result = []
    for action in actions:
        if action not in MOVES:
            raise ValueError(f"unknown movement command: {action}")
        dr, dc = MOVES[action]
        cell = (belief.pos[0] + dr, belief.pos[1] + dc)
        if (0 <= cell[0] < belief.size and 0 <= cell[1] < belief.size
                and belief.terrain.get(cell) != "wall"):
            result.append(action)
    return result


def _choose(items, rng):
    return items[0] if rng is None else rng.choice(items)


def greedy_action(belief, rng=None, actions=tuple(MOVES)):
    """Pursue the nearest reachable known target, then the nearest frontier.

    Routes use observed traversable cells and minimize steps first, hazards
    second. Equally good goals can be randomized with rng. With a zero-radius
    sensor, standing on a frontier requires entering a still-unknown neighbor.
    None means no useful reachable target or frontier remains.
    """
    actions = tuple(actions)
    legal = available_actions(belief, actions)
    if not legal or belief.remaining_targets == 0:
        return None
    start = belief.pos
    costs = {start: (0, 0)}
    first_moves = {start: None}
    heap = [(0, 0, start)]
    while heap:
        steps, hazards, cell = heapq.heappop(heap)
        if costs[cell] != (steps, hazards):
            continue
        for action in actions:
            dr, dc = MOVES[action]
            neighbor = (cell[0] + dr, cell[1] + dc)
            kind = belief.terrain.get(neighbor)
            if kind not in ("free", "hazard"):
                continue
            cost = (steps + 1, hazards + (kind == "hazard"))
            if neighbor not in costs or cost < costs[neighbor]:
                costs[neighbor] = cost
                first_moves[neighbor] = action if cell == start else first_moves[cell]
                heapq.heappush(heap, (*cost, neighbor))

    goals = [cell for cell in sorted(belief.known_targets)
             if cell in costs and cell != start]
    if goals:
        best = min(costs[cell] for cell in goals)
        goal = _choose([cell for cell in goals if costs[cell] == best], rng)
        return first_moves[goal]

    frontiers = []
    for cell in sorted(costs):
        for action in actions:
            dr, dc = MOVES[action]
            neighbor = (cell[0] + dr, cell[1] + dc)
            if (0 <= neighbor[0] < belief.size and 0 <= neighbor[1] < belief.size
                    and neighbor not in belief.terrain):
                frontiers.append(cell)
                break
    if not frontiers:
        return None
    best = min(costs[cell] for cell in frontiers)
    goal = _choose([cell for cell in frontiers if costs[cell] == best], rng)
    if goal != start:
        return first_moves[goal]
    unknown_moves = [action for action in legal
                     if (start[0] + MOVES[action][0], start[1] + MOVES[action][1])
                     not in belief.terrain]
    return _choose(unknown_moves, rng) if unknown_moves else None
