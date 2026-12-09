"""Pack the rover's public state for independent posterior-predictive rollouts."""
import ctypes as ct
from functools import lru_cache

from belief import Belief
from build_rollout import LIBRARY
from gridworld import Feature, HAZARD_RATE, SIZE, Terrain
from navigation import Waypoint

GRID = ct.c_uint8 * (SIZE * SIZE)
ZONES = {kind: i for i, kind in enumerate(Terrain)}
FEATURES = {Feature.EMPTY: 1, Feature.SAMPLE: 2, Feature.HAZARD: 3}
COLLECTED = 4
HORIZON = 20


@lru_cache(maxsize=1)
def kernel():
    if not LIBRARY.exists():
        raise RuntimeError("Build the rollout library first: python build_rollout.py")
    library = ct.CDLL(str(LIBRARY))
    try:
        function = library.simulate_with_belief_mode
    except AttributeError as exc:
        raise RuntimeError("Rebuild the rollout library: python build_rollout.py") from exc
    byte_ptr, int_ptr = ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_int)
    function.argtypes = [byte_ptr, byte_ptr, int_ptr, ct.c_int, ct.c_int, ct.c_double, ct.c_uint64,
                         ct.c_int, ct.c_int, int_ptr, ct.c_int, ct.c_int,
                         int_ptr, int_ptr, byte_ptr, int_ptr]
    function.restype = ct.c_int
    return function


def index(cell):
    return cell[0] * SIZE + cell[1]


@lru_cache(maxsize=16)
def terrain_grid(terrain):
    return GRID(*(ZONES[kind] for row in terrain for kind in row))


class Rollouts:
    def __init__(self, belief: Belief, collected, position, battery, flat_belief, *, posterior_mean=False):
        self.terrain = terrain_grid(belief.terrain)
        self.history = GRID()
        for cell, feature in belief.observed.items():
            self.history[index(cell)] = COLLECTED if cell in collected else FEATURES[feature]
        self.counts = (ct.c_int * 8)(*(count for kind in Terrain
                                      for count in (belief.rates[kind].alpha, belief.rates[kind].beta)))
        self.flat = flat_belief
        self.posterior_mean = posterior_mean
        self.position = index(position)
        self.battery = int(battery)
        self.paths = {}

    def __call__(self, waypoint: Waypoint, seed: int, *, trace=False):
        if waypoint.cell not in self.paths:
            path = waypoint.route.path
            self.paths[waypoint.cell] = (ct.c_int * len(path))(*map(index, path))
        path = self.paths[waypoint.cell]
        positions = (ct.c_int * HORIZON)() if trace else None
        scores = (ct.c_int * HORIZON)() if trace else None
        memory = GRID() if trace else None
        moves = ct.c_int()
        score = kernel()(self.terrain, self.history, self.counts, self.flat, self.posterior_mean, HAZARD_RATE,
                         seed, self.position, self.battery, path, len(path), waypoint.sample,
                         positions, scores, memory, ct.byref(moves))
        if trace:
            return (score, [divmod(p, SIZE) for p in positions[:moves.value]],
                    scores[:moves.value], bytes(memory))
        return score
