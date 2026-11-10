"""Observation-only belief tracker for the first rover demo.

The rover knows the total target count and uses a flat prior over unseen cells.
This is an approximation to gridworld's structured placement rules: target
spacing, terrain correlations, and map-family patterns are not inferred here.
Observed terrain is certain because GridEnv's sensor is perfect.
"""

from dataclasses import dataclass, field


Cell = tuple[int, int]
_KINDS = frozenset({"free", "wall", "hazard"})


@dataclass
class BeliefState:
    """Remember observations and derive probabilities of uncollected targets.

    Construct a fresh instance for each mission. Pass the publicly supplied
    target count, then feed update() the dictionaries returned by GridEnv.reset()
    and GridEnv.step(). The tracker never receives the hidden map or an action.

    Every unseen candidate has the same marginal probability. The fixed total
    count still makes candidate cells dependent; these probabilities are not
    independent coin-flip probabilities for sampling complete worlds.
    """

    size: int
    total_targets: int
    terrain: dict[Cell, str] = field(default_factory=dict, init=False)
    discovered: set[Cell] = field(default_factory=set, init=False)
    collected: set[Cell] = field(default_factory=set, init=False)
    candidates: set[Cell] = field(init=False)
    pos: Cell | None = field(default=None, init=False)
    time_left: float | None = field(default=None, init=False)
    score: float = field(default=0.0, init=False)
    done: bool = field(default=False, init=False)

    def __post_init__(self):
        if type(self.size) is not int or self.size <= 0:
            raise ValueError("size must be a positive integer")
        if type(self.total_targets) is not int or not 0 <= self.total_targets <= self.size ** 2:
            raise ValueError("total_targets must be an integer between zero and the cell count")
        self.candidates = {(r, c) for r in range(self.size) for c in range(self.size)}

    @property
    def undiscovered_targets(self):
        """Targets whose locations have not yet been observed."""
        return self.total_targets - len(self.discovered)

    @property
    def remaining_targets(self):
        """All uncollected targets, including discovered ones."""
        return self.total_targets - len(self.collected)

    @property
    def known_targets(self):
        """A new set of discovered target locations that remain uncollected."""
        return self.discovered - self.collected

    @property
    def unseen_probability(self):
        """Probability of a target at any one unseen candidate cell."""
        if not self.candidates:
            return 0.0
        return self.undiscovered_targets / len(self.candidates)

    def target_probability(self, cell):
        """Return the marginal probability of an uncollected target at cell."""
        self._check_cell(cell)
        if cell in self.collected:
            return 0.0
        if cell in self.discovered:
            return 1.0
        if cell in self.candidates:
            return self.unseen_probability
        return 0.0

    def target_probabilities(self):
        """Return a fresh row-major matrix for a display or a policy to inspect.

        Its entries sum to remaining_targets, not necessarily to one.
        """
        return [[self.target_probability((r, c)) for c in range(self.size)]
                for r in range(self.size)]

    def update(self, observation):
        """Apply a GridEnv observation, retaining facts from earlier observations.

        new_cells[*]['reward'] describes original target presence, even after
        collection. observation['reward'] > 0 reports collection at 'pos'.
        Feed observations in mission order. Reapplying the latest observation
        is idempotent. Contradictory observations or a target count inconsistent
        with the observations raise ValueError and leave the belief unchanged.
        """
        pos = observation["pos"]
        self._check_cell(pos)
        time_left = observation["time_left"]
        score = observation["score"]
        done = observation["done"]
        reward = observation["reward"]
        new_cells = observation["new_cells"]

        terrain = self.terrain.copy()
        discovered = self.discovered.copy()
        collected = self.collected.copy()

        for cell, reading in new_cells.items():
            self._check_cell(cell)
            kind, has_target = reading["kind"], reading["reward"]
            if kind not in _KINDS or type(has_target) is not bool:
                raise ValueError("cell readings require a known terrain kind and boolean reward")
            if has_target and kind != "free":
                raise ValueError("targets must be on free cells")
            if cell in terrain and (terrain[cell] != kind or (cell in discovered) != has_target):
                raise ValueError(f"observation contradicts the previously observed cell {cell}")
            terrain[cell] = kind
            if has_target:
                discovered.add(cell)

        if reward > 0:
            if pos not in discovered:
                raise ValueError("a collected target must have an observed target location")
            collected.add(pos)

        candidates = self.candidates.difference(terrain)
        hidden_targets = self.total_targets - len(discovered)
        if not 0 <= hidden_targets <= len(candidates):
            raise ValueError("observations are inconsistent with total_targets")

        self.terrain = terrain
        self.discovered = discovered
        self.collected = collected
        self.candidates = candidates
        self.pos = pos
        self.time_left = time_left
        self.score = score
        self.done = done

    def _check_cell(self, cell):
        if (not isinstance(cell, tuple) or len(cell) != 2
                or any(type(coordinate) is not int for coordinate in cell)
                or not all(0 <= coordinate < self.size for coordinate in cell)):
            raise ValueError("cell must be a (row, column) tuple inside the map")
