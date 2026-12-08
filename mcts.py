"""Belief-aware Monte Carlo tree search for the autonomous rover demo.

The search tree branches on actions and observations, not hidden sampled maps.
Each simulation starts with a fresh world from the flat belief approximation.
Policies can inspect only the evolving simulated belief; GridEnv alone owns the
sampled terrain and target truth. Search is rebuilt after each real observation.

Values are undiscounted additional sample rewards minus hazard penalties, cut
off at max_depth or the available battery. Rollouts budget the same fixed future
planning effort as the real policy. This is a finite-budget POMCP-style search,
not an exact POMDP solver or a guarantee of improvement over the greedy policy.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import math
import random

from gridworld import MOVES
from navigation import available_actions, greedy_action
from sampler import WorldSampler


@dataclass
class Decision:
    action: str | None
    simulations: int = 0
    action_stats: dict = field(default_factory=dict)
    progress: list[dict] = field(default_factory=list)
    rollout_paths: list[list[tuple[int, int]]] = field(default_factory=list)


@dataclass
class _ActionNode:
    visits: int = 0
    total: float = 0.0
    squares: float = 0.0
    observations: dict = field(default_factory=dict)

    @property
    def value(self):
        return self.total / self.visits if self.visits else 0.0


@dataclass
class _HistoryNode:
    visits: int = 0
    actions: dict[str, _ActionNode] = field(default_factory=dict)


class MCTSPlanner:
    """Choose one action using only the caller's current BeliefState.

    plan() leaves that belief untouched and does not charge a real environment.
    Its caller must charge exactly Decision.simulations before executing the
    chosen action. One unit of movement energy is reserved when setting the
    simulation count. A seeded planner is repeatable across the same sequence
    of observations; its private RNG continues across successive decisions.

    charge_future: whether imagined later steps also pay for planning. The real
    battery is always charged by the caller, whatever this is set to.
    switch_margin: None picks the best average. A number keeps greedy's move
    unless another move leads it by more than that many standard errors.
    """

    def __init__(self, simulations=50, sim_price=0.01, max_depth=20, seed=0,
                 actions=tuple(MOVES), wall_density=0.12, hazard_density=0.05,
                 sensor_radius=1, reward=10.0, hazard_penalty=2.0,
                 exploration=None, charge_future=True, switch_margin=None):
        if type(simulations) is not int or simulations < 0:
            raise ValueError("simulations must be a nonnegative integer")
        if type(max_depth) is not int or max_depth <= 0:
            raise ValueError("max_depth must be a positive integer")
        if not math.isfinite(sim_price) or sim_price < 0:
            raise ValueError("sim_price must be finite and nonnegative")
        if not math.isfinite(reward) or reward <= 0:
            raise ValueError("reward must be finite and positive")
        if not math.isfinite(hazard_penalty) or hazard_penalty < 0:
            raise ValueError("hazard_penalty must be finite and nonnegative")
        self.actions = tuple(actions)
        if (not self.actions or len(set(self.actions)) != len(self.actions)
                or any(action not in MOVES for action in self.actions)):
            raise ValueError("actions must be unique supported environment commands")
        if exploration is None:
            exploration = reward * math.sqrt(2.0)
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and nonnegative")

        if switch_margin is not None and (not math.isfinite(switch_margin) or switch_margin < 0):
            raise ValueError("switch_margin must be None or finite and nonnegative")

        self.charge_future = bool(charge_future)
        self.switch_margin = switch_margin
        self.simulations = simulations
        self.sim_price = float(sim_price)
        self.max_depth = max_depth
        self.exploration = float(exploration)
        self.rng = random.Random(seed)
        self.sampler = WorldSampler(wall_density=wall_density,
                                    hazard_density=hazard_density,
                                    reward=reward, hazard_penalty=hazard_penalty,
                                    sim_price=sim_price, sensor_radius=sensor_radius)

    def affordable_simulations(self, time_left):
        """Return a capped count that leaves at least one real move affordable."""
        if not math.isfinite(time_left):
            raise ValueError("time_left must be finite")
        if time_left < 1.0:
            return 0
        if self.sim_price == 0:
            return self.simulations
        count = min(self.simulations,
                    max(0, math.floor((time_left - 1.0) / self.sim_price + 1e-9)))
        # Be conservative at floating-point boundaries: GridEnv tests time < 1.
        while count and time_left - count * self.sim_price < 1.0:
            count -= 1
        return count

    def plan(self, belief):
        if belief.pos is None or belief.time_left is None:
            raise ValueError("update the belief with an initial observation before planning")
        if not math.isfinite(belief.time_left):
            raise ValueError("time_left must be finite")
        if belief.done or belief.remaining_targets == 0 or belief.time_left < 1:
            return Decision(None)
        actions = available_actions(belief, self.actions)
        if not actions:
            return Decision(None)

        count = self.affordable_simulations(belief.time_left)
        if count == 0:
            return Decision(greedy_action(belief, actions=self.actions))

        root = _HistoryNode(actions={action: _ActionNode() for action in actions})
        energy_after_planning = belief.time_left - count * self.sim_price
        progress = []
        paths = []
        interval = max(1, math.ceil(count / 12))
        for completed in range(1, count + 1):
            env = self.sampler.sample(belief, self.rng, time_left=energy_after_planning)
            simulated_belief = deepcopy(belief)
            simulated_belief.time_left = energy_after_planning
            path = [belief.pos]
            self._simulate(env, simulated_belief, root, depth=0, path=path)
            if len(paths) < 4:
                paths.append(path)
            if completed == 1 or completed % interval == 0 or completed == count:
                stats = self._stats(root)
                progress.append({
                    "simulations": completed,
                    "planned_simulations": count,
                    "planning_energy": completed * self.sim_price,
                    "action_stats": stats,
                    "best_action": self._best_action(root, belief),
                    "rollout_path": path,
                })

        return Decision(action=self._best_action(root, belief), simulations=count,
                        action_stats=self._stats(root), progress=progress,
                        rollout_paths=paths)

    @staticmethod
    def _observation_key(observation):
        cells = tuple(sorted((cell, reading["kind"], reading["reward"])
                             for cell, reading in observation["new_cells"].items()))
        return (observation["pos"], cells, observation["bumped"],
                observation["reward"], observation["done"])

    def _future_planning(self, env, belief):
        """Budget future replanning in this hypothetical world, without searching."""
        count = self.affordable_simulations(env.time_left) if self.charge_future else 0
        if count:
            env.charge_thinking(count)
        belief.time_left = env.time_left
        belief.done = env.done

    def _simulate(self, env, belief, node, depth, path):
        node.visits += 1
        if depth >= self.max_depth or env.done or belief.remaining_targets == 0:
            return 0.0
        if depth:
            self._future_planning(env, belief)
        if env.done or env.time_left < 1.0:
            return 0.0
        actions = available_actions(belief, self.actions)
        if not actions:
            return 0.0
        for action in actions:
            node.actions.setdefault(action, _ActionNode())

        unvisited = [action for action in actions if node.actions[action].visits == 0]
        if unvisited:
            preferred = greedy_action(belief, actions=self.actions)
            action = preferred if preferred in unvisited else self.rng.choice(unvisited)
        else:
            log_visits = math.log(max(1, node.visits))
            action = max(actions, key=lambda candidate:
                         node.actions[candidate].value + self.exploration *
                         math.sqrt(log_visits / node.actions[candidate].visits))

        observation = env.step(action)
        belief.update(observation)
        path.append(observation["pos"])
        value = observation["reward"] - observation["penalty"]
        branch = node.actions[action]
        key = self._observation_key(observation)
        if key not in branch.observations:
            branch.observations[key] = _HistoryNode(visits=1)
            value += self._rollout(env, belief, depth + 1, path)
        else:
            value += self._simulate(env, belief, branch.observations[key], depth + 1, path)
        branch.visits += 1
        branch.total += value
        branch.squares += value * value
        return value

    def _rollout(self, env, belief, depth, path):
        value = 0.0
        while depth < self.max_depth and not env.done and belief.remaining_targets:
            self._future_planning(env, belief)
            if env.done or env.time_left < 1.0:
                break
            action = greedy_action(belief, rng=self.rng, actions=self.actions)
            if action is None:
                break
            observation = env.step(action)
            belief.update(observation)
            path.append(observation["pos"])
            value += observation["reward"] - observation["penalty"]
            depth += 1
        return value

    @staticmethod
    def _stats(root):
        return {action: {"visits": branch.visits, "value": branch.value}
                for action, branch in root.actions.items()}

    def _best_action(self, root, belief):
        visited = [action for action, branch in root.actions.items() if branch.visits]
        if not visited:
            return greedy_action(belief, actions=self.actions)
        preferred = greedy_action(belief, actions=self.actions)
        best = max(visited, key=lambda action: (root.actions[action].value,
                                               root.actions[action].visits,
                                               action == preferred))
        if self.switch_margin is None or preferred not in visited or best == preferred:
            return best
        return best if self._clearly_better(root, best, preferred) else preferred

    def _clearly_better(self, root, best, preferred):
        """Is best ahead of preferred by more than switch_margin standard errors?

        The spread is pooled over all first moves, because one move alone often
        has too few simulations to show its own spread.
        """
        tried = [branch for branch in root.actions.values() if branch.visits]
        spare = sum(branch.visits for branch in tried) - len(tried)
        if spare <= 0:
            return False
        spread = sum(max(0.0, branch.squares - branch.total ** 2 / branch.visits)
                     for branch in tried) / spare
        a, b = root.actions[best], root.actions[preferred]
        error = math.sqrt(spread * (1 / a.visits + 1 / b.visits))
        return a.value - b.value > self.switch_margin * error
