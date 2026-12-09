"""Replay eligible decisions from a greedy mission on the same true map."""
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction

from planner import BATCH, CAP, Planner
from rollout import Rollouts


def frontier_decision(choices):
    return len(choices) >= 2 and all(not choice.sample for choice in choices)


def check_ledger(result):
    driven = result.driving_battery
    planned = Decimal(str(result.planning_battery))
    remaining = Decimal(str(result.battery))
    if min(driven, planned, remaining) < 0 or driven + planned + remaining != 100:
        raise ValueError("Mission battery ledger does not balance")


def finish_branch(snapshot, waypoint, price, bought, *, trace=False):
    branch = snapshot.fork(Planner())
    cost = price * bought
    branch.charge_planning(cost)
    post_charge = branch.battery
    branch.drive(waypoint)
    branch_record = dict(waypoint=waypoint.cell, initial_path=waypoint.route.path,
                         planning_cost=float(cost), battery_after_planning=float(post_charge),
                         position_after_route=branch.position, score_after_route=branch.score)
    result = branch.run()
    check_ledger(result)
    branch_record.update(final_score=result.score, driving_battery=result.driving_battery,
                         remaining_battery=result.battery)
    if trace:
        branch_record["greedy_continuation"] = [
            {key: decision[key] for key in ("position", "waypoint", "battery_before")}
            for decision in result.decision_log]
    return branch_record


def first_batch_choice(tape):
    returns = defaultdict(list)
    for cell, _, score in tape[:BATCH]:
        returns[cell].append(score)
    return min(returns, key=lambda cell: (-Fraction(sum(returns[cell]), len(returns[cell])), cell))


def replay_policy(choices, battery, tape, policy, price, seed, threshold):
    rows = iter(tape)

    def replay(waypoint, rollout_seed):
        cell, expected_seed, score = next(rows)
        if (waypoint.cell, rollout_seed) != (cell, expected_seed):
            raise ValueError("Planner allocation or seed differs from the Fixed-200 sequence")
        return score

    return Planner(policy, price, seed, threshold).decide(choices, battery, replay)


def audit_decision(snapshot, choices, decision, map_seed, seed, prices, threshold, *, trace=False):
    eligible = [price for price in prices if snapshot.battery >= 1 + CAP * Decimal(price)]
    if not frontier_decision(choices) or not eligible:
        return [], None

    simulate = Rollouts(snapshot.belief, snapshot.collected, snapshot.position, snapshot.battery, False)
    tape = []

    def record(waypoint, rollout_seed):
        score = simulate(waypoint, rollout_seed)
        tape.append((waypoint.cell, rollout_seed, score))
        return score

    last, last_log = Planner("fixed-200", eligible[0], seed).decide(choices, snapshot.battery, record)
    first, first_log = replay_policy(choices, snapshot.battery, tape, "fixed-20", eligible[0], seed, threshold)
    if (len(tape) != CAP or first.cell != first_batch_choice(tape)
            or last_log["first_batch"] != first_log["first_batch"]):
        raise ValueError("Fixed-200 trace does not reproduce the Fixed-20 choice")
    flipped = first.cell != last.cell

    rows = []
    details = []
    for label in eligible:
        price = Decimal(label)
        adaptive, adaptive_log = replay_policy(choices, snapshot.battery, tape, "adaptive", price,
                                              seed, threshold)
        branch20 = finish_branch(snapshot, first, price, BATCH, trace=trace)
        branch200 = finish_branch(snapshot, last, price, CAP, trace=trace)
        difference = branch200["final_score"] - branch20["final_score"]
        if price == 0 and not flipped and difference != 0:
            raise ValueError("An unchanged waypoint produced different scores at zero price")
        bought = adaptive_log["simulations_bought"]
        row = dict(map_seed=map_seed, decision=decision, planner_seed=seed, price=label,
                   row=snapshot.position[0], column=snapshot.position[1], battery=float(snapshot.battery),
                   candidate_count=len(choices), score_at_decision=snapshot.score, flipped=flipped,
                   waypoint_20=first.cell, waypoint_200=last.cell, waypoint_adaptive=adaptive.cell,
                   cost_20=branch20["planning_cost"], cost_200=branch200["planning_cost"],
                   score_20=branch20["final_score"], score_200=branch200["final_score"],
                   score_difference=difference, adaptive_simulations=bought,
                   adaptive_cost=float(bought*price), adaptive_stop=adaptive_log["stop"],
                   first_batch_gap=first_log["first_batch_gap"])
        rows.append(row)
        if trace:
            adaptive_branch = finish_branch(snapshot, adaptive, price, bought, trace=True)
            details.append(dict(**row, branch_20=branch20, branch_200=branch200,
                                adaptive_branch=adaptive_branch))

    example = None
    if trace:
        example = dict(
            map_seed=map_seed, planner_seed=seed, greedy_decision=decision, position=snapshot.position,
            battery=float(snapshot.battery), score=snapshot.score, observed=[
                dict(cell=cell, feature=feature.value)
                for cell, feature in sorted(snapshot.belief.observed.items())],
            collected=sorted(snapshot.collected), belief={
                terrain.value: vars(rate) for terrain, rate in snapshot.belief.rates.items()},
            candidates=[dict(cell=w.cell, path=w.route.path, cost=w.route.cost) for w in choices],
            simulation_sequence=[dict(cell=cell, seed=str(rollout_seed), score=score)
                                 for cell, rollout_seed, score in tape],
            first_batch=first_log["first_batch"], final_estimates=last_log["final_estimates"],
            branches_by_price=details)
    return rows, example
