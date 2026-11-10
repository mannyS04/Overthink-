"""Sample hypothetical continuations from the demo's flat belief model.

Targets are sampled first, uniformly without replacement, and forced onto free
terrain. Other unseen terrain uses fixed, spatially uniform probabilities.
This deliberately approximates the generator: spacing, structured walls, and
global reachability are not inferred or enforced. No real hidden map is read.
"""

import math

from gridworld import FREE, HAZARD, WALL, GridEnv, GridMap


class WorldSampler:
    def __init__(self, wall_density=0.12, hazard_density=0.05, reward=10.0,
                 hazard_penalty=2.0, sim_price=0.01, sensor_radius=1):
        if (not math.isfinite(wall_density) or not math.isfinite(hazard_density)
                or wall_density < 0 or hazard_density < 0
                or wall_density + hazard_density > 1):
            raise ValueError("terrain probabilities must be nonnegative and sum to at most one")
        for name, value in (("reward", reward), ("hazard_penalty", hazard_penalty),
                            ("sim_price", sim_price)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if type(sensor_radius) is not int or sensor_radius < 0:
            raise ValueError("sensor_radius must be a nonnegative integer")
        self.wall_density = wall_density
        self.hazard_density = hazard_density
        self.reward = reward
        self.hazard_penalty = hazard_penalty
        self.sim_price = sim_price
        self.sensor_radius = sensor_radius

    def sample(self, belief, rng, time_left=None):
        """Return a private simulated GridEnv initialized from observed facts.

        Its hidden grid belongs to the simulator; policies should use only the
        belief and observations produced by step(). Counters start afresh, while
        observed score, collected locations, and remembered cells carry over.
        """
        if belief.pos is None or belief.time_left is None:
            raise ValueError("sample requires a belief initialized by an observation")
        clock = belief.time_left if time_left is None else time_left
        if not math.isfinite(clock) or clock < 0:
            raise ValueError("time_left must be finite and nonnegative")
        hidden = set(rng.sample(sorted(belief.candidates), belief.undiscovered_targets))
        rewards = set(belief.discovered) | hidden
        kinds = {"free": FREE, "wall": WALL, "hazard": HAZARD}
        grid = []
        for r in range(belief.size):
            row = []
            for c in range(belief.size):
                cell = (r, c)
                if cell in belief.terrain:
                    kind = kinds[belief.terrain[cell]]
                elif cell in rewards or cell == belief.pos:
                    kind = FREE
                else:
                    draw = rng.random()
                    kind = (WALL if draw < self.wall_density else HAZARD
                            if draw < self.wall_density + self.hazard_density else FREE)
                row.append(kind)
            grid.append(tuple(row))
        gmap = GridMap(
            size=belief.size, grid=tuple(grid), start=belief.pos,
            rewards=tuple(sorted(rewards)), empty_rings=(), clock=float(clock),
            open_cells=sum(kind != WALL for row in grid for kind in row),
            detour=0.0, greedy=0.0, route_steps=0, route_hazards=0,
            family="belief", seed=-1,
        )
        env = GridEnv(gmap, reward=self.reward, hazard_penalty=self.hazard_penalty,
                      sim_price=self.sim_price, sensor_radius=self.sensor_radius)
        # GridEnv's constructor senses its own map. Replace that transient memory
        # with the real observation history so sampling reveals no new facts.
        env.known = {cell: kinds[kind] for cell, kind in belief.terrain.items()}
        env.known_rewards = set(belief.discovered)
        env.collected = set(belief.collected)
        env.score = belief.score
        env.done = belief.done or belief.remaining_targets == 0 or clock <= 0
        if env.done:
            env.end_reason = "all_found" if belief.remaining_targets == 0 else "clock_empty"
        return env
