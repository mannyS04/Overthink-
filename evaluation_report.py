"""Validate pairing and aggregate held-out episodes and replay outcomes."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
import random
from statistics import mean

EPISODE_METRICS = ("score", "driving_battery", "planning_battery", "battery", "samples",
                   "hazard_entries", "fraction_observed", "decisions")
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 37915


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile(sorted_values, p):
    i = (len(sorted_values)-1)*p
    lo, hi = math.floor(i), math.ceil(i)
    return sorted_values[lo] + (i-lo)*(sorted_values[hi]-sorted_values[lo])


def interval(map_values, resamples):
    ordered = sorted(mean(map_values[i] for i in sample) for sample in resamples)
    return [percentile(ordered, 0.025), percentile(ordered, 0.975)]


def score_by_map(rows, maps, seeds):
    return [mean(rows[m, seed]["score"] for seed in seeds) for m in maps]


def aggregate_episodes(episodes, maps, seeds):
    decisions = [decision for ep in episodes.values() for decision in ep["decision_log"]]
    first_batch = [d for d in decisions if d["first_batch"] is not None]
    zero = sum(d["first_batch_all_zero_variance"] for d in first_batch)
    grouped = defaultdict(list)
    for d in first_batch:
        grouped[d["simulations_bought"]].append(d)
    relationship = [
        dict(simulations=n, decisions=len(group),
             mean_first_batch_gap=mean(d["first_batch_gap"] for d in group),
             mean_first_batch_variance=mean(mean(s["variance"] for s in d["first_batch"]) for d in group))
        for n, group in sorted(grouped.items())]
    return dict(episodes=len(episodes), maps=len(maps), planner_seeds_per_map=len(seeds),
                **{f"mean_{k}": mean(e[k] for e in episodes.values()) for k in EPISODE_METRICS},
                total_route_decisions=len(decisions),
                mean_planning_decisions_per_episode=len(first_batch)/len(episodes),
                mean_candidate_count=mean(d["candidate_count"] for d in decisions),
                candidate_count_distribution=dict(sorted(Counter(d["candidate_count"] for d in decisions).items())),
                simulations_per_decision=dict(sorted(Counter(d["simulations_bought"] for d in decisions).items())),
                affordable_20_rate=mean(d["affordable_20"] for d in decisions),
                affordable_200_rate=mean(d["affordable_200"] for d in decisions),
                first_batches=len(first_batch), zero_variance_first_batches=zero,
                zero_variance_first_batch_rate=zero/len(first_batch) if first_batch else None,
                simulations_by_first_batch_gap_and_variance=relationship)


def audit_summary(rows):
    flipped = [r for r in rows if r["flipped"]]
    unchanged = [r for r in rows if not r["flipped"]]
    groups = {}
    for name, group in (("flipped", flipped), ("unchanged", unchanged)):
        diffs = [r["score_difference"] for r in group]
        groups[name] = dict(replays=len(group), gains=sum(d > 0 for d in diffs),
                            ties=sum(d == 0 for d in diffs), losses=sum(d < 0 for d in diffs),
                            mean_score_difference=mean(diffs) if group else None,
                            mean_adaptive_simulations=mean(r["adaptive_simulations"] for r in group)
                            if group else None,
                            adaptive_simulation_distribution=dict(sorted(Counter(
                                r["adaptive_simulations"] for r in group).items())))
    return dict(qualifying_decisions=len({(r["map_seed"], r["decision"]) for r in rows}),
                replays=len(rows), flip_rate=len(flipped)/len(rows),
                mean_score_difference=mean(r["score_difference"] for r in rows), **groups)


def export_results(output, paths, details, policies):
    maps = details["map_seeds"]
    prices = details["prices"]
    seeds = details["frozen"]["planner_seeds"]
    fixed_budgets = details["frozen"]["fixed_budget_by_price"]
    by_policy = defaultdict(dict)
    all_audit = []
    traces = []
    episode_rows = []
    expected_keys = {(policy, price) for policy in policies for price in prices}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf8") as stream:
            block = json.load(stream)
        for episode in block["episodes"]:
            group = by_policy[episode["policy"], episode["price"]]
            pair = episode["map_seed"], episode["planner_seed"]
            if pair in group:
                raise ValueError(f"Duplicate held-out episode {pair}")
            group[pair] = episode
            episode_rows.append({k: v for k, v in episode.items() if k != "decision_log"})
        all_audit.extend(block["audit"])
        if block["trace"]:
            traces.append(block["trace"])
        for price in prices:
            expected_audit = {(state["decision"], seed) for state in block["states"]
                              if state["battery"] >= 1 + 200*float(price) for seed in seeds}
            recorded_audit = [(row["decision"], row["planner_seed"]) for row in block["audit"]
                              if row["price"] == price]
            if len(recorded_audit) != len(expected_audit) or set(recorded_audit) != expected_audit:
                raise ValueError(f"Incomplete replay audit for map {block['map_seed']} at price {price}")
    expected_pairs = {(m, seed) for m in maps for seed in seeds}
    if set(by_policy) != expected_keys or any(set(group) != expected_pairs for group in by_policy.values()):
        raise ValueError("Incomplete held-out pairing")
    for price in prices:
        group = by_policy["greedy", price]
        for m in maps:
            if any(group[m, seed]["decision_log"] != group[m, seeds[0]]["decision_log"]
                   for seed in seeds):
                raise ValueError("Greedy took different routes across planner seeds")

    rng = random.Random(BOOTSTRAP_SEED)
    indices = [rng.choices(range(len(maps)), k=len(maps)) for _ in range(BOOTSTRAPS)]
    metrics, comparisons, map_differences = [], [], []
    fresh_maps = details.get("fresh_map_seeds", ())
    fresh_positions = [i for i, seed in enumerate(maps) if seed in fresh_maps]
    fresh_comparisons = []
    fresh_indices = [rng.choices(range(len(fresh_maps)), k=len(fresh_maps))
                     for _ in range(BOOTSTRAPS)] if fresh_maps else []
    for price in prices:
        baseline = f"fixed-{fixed_budgets[price]}"
        for policy in policies:
            group = by_policy[policy, price]
            scores = score_by_map(group, maps, seeds)
            metrics.append(dict(price=price, policy=policy, **aggregate_episodes(group, maps, seeds),
                                score_ci95=interval(scores, indices)))
        for lhs, rhs in (("adaptive", baseline), (baseline, "flat-belief"), (baseline, "posterior-mean")):
            a, b = by_policy[lhs, price], by_policy[rhs, price]
            diffs = [mean(a[m, seed]["score"]-b[m, seed]["score"] for seed in seeds) for m in maps]
            lo, hi = interval(diffs, indices)
            comparisons.append(dict(price=price, policy=lhs, comparator=rhs,
                                    mean_difference=mean(diffs), ci95_lower=lo, ci95_upper=hi))
            if fresh_maps:
                fresh_diffs = [diffs[i] for i in fresh_positions]
                lo, hi = interval(fresh_diffs, fresh_indices)
                fresh_comparisons.append(dict(price=price, policy=lhs, comparator=rhs,
                                              mean_difference=mean(fresh_diffs),
                                              ci95_lower=lo, ci95_upper=hi))
            map_differences.extend(dict(price=price, policy=lhs, comparator=rhs, map_seed=m,
                                        mean_seed_difference=d) for m, d in zip(maps, diffs))

    audits = {price: audit_summary([r for r in all_audit if r["price"] == price]) for price in prices}
    report = dict(**details, episodes=len(episode_rows), bootstrap_resamples=BOOTSTRAPS,
                  bootstrap_seed=BOOTSTRAP_SEED, policy_metrics=metrics,
                  paired_score_differences=comparisons, decision_flip_audit=audits)
    if fresh_maps:
        report["fresh_paired_score_differences"] = fresh_comparisons
        write_csv(output / "fresh_paired_score_differences.csv", fresh_comparisons)
    write_json(output / "summary.json", report)
    write_csv(output / "episodes.csv", episode_rows)
    write_csv(output / "paired_score_differences.csv", comparisons)
    write_csv(output / "paired_map_differences.csv", map_differences)
    write_csv(output / "decision_flips.csv", all_audit)
    trace = next((t for t in traces if any(r["flipped"] for r in t["branches_by_price"])), traces[0])
    write_json(output / "single_map_trace.json", trace)
    (output / "summary.md").write_text(markdown_report(report, trace), encoding="utf8")


def markdown_report(report, trace):
    prices = report["prices"]
    labels = ("greedy", "fixed-20", "fixed-60", "fixed-200", "adaptive", "flat-belief", "posterior-mean")
    metrics = {(m["price"], m["policy"]): m for m in report["policy_metrics"]}
    lines = [
        "# Held-out rover evaluation", "",
        f"{report['episodes']:,} episode records from {len(report['map_seeds'])} maps and five planner "
        "seeds per map. Greedy shares one trajectory across all seeds and prices on each map.",
        "Adaptive uses λ = 16. Both belief ablations use Fixed-200 at zero price and "
        "Fixed-20 at each positive price.", "",
        "## Mean mission score and planning decisions", "",
        "Each cell shows mean score / mean decisions that bought at least one batch.", "",
        "| Price | Greedy | Fixed-20 | Fixed-60 | Fixed-200 | Adaptive | Flat belief | Posterior mean |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for price in prices:
        cells = [f"{m['mean_score']:.2f} / {m['mean_planning_decisions_per_episode']:.2f}"
                 for m in (metrics[price, policy] for policy in labels)]
        lines.append("| " + " | ".join([price, *cells]) + " |")
    lines += ["", "## Paired score differences", "",
              "Average the five seed differences within each map. The 95% intervals use "
              "10,000 percentile bootstrap samples of whole maps.", "",
              "| Price | Policy − comparator | Mean difference | 95% CI |",
              "|---:|---|---:|---:|"]
    for row in report["paired_score_differences"]:
        lines.append(f"| {row['price']} | {row['policy']} − {row['comparator']} | "
                     f"{row['mean_difference']:+.2f} | [{row['ci95_lower']:+.2f}, {row['ci95_upper']:+.2f}] |")
    if "fresh_paired_score_differences" in report:
        lines += ["", f"## Replication on {len(report['fresh_map_seeds'])} fresh maps", "",
                  "The full estimate above includes the original 25 maps. The table below uses "
                  "only seeds 100025–100099.", "",
                  "| Price | Policy − comparator | Mean difference | 95% CI |",
                  "|---:|---|---:|---:|"]
        for row in report["fresh_paired_score_differences"]:
            lines.append(f"| {row['price']} | {row['policy']} − {row['comparator']} | "
                         f"{row['mean_difference']:+.2f} | [{row['ci95_lower']:+.2f}, {row['ci95_upper']:+.2f}] |")
    lines += ["", "## Decision-flip audit", "",
              "Each qualifying Greedy decision has five replays, one per planner seed. Changes in "
              "score are the 200-rollout branch minus the 20-rollout branch.", "",
              "| Price | Qualifying decisions | Replays | Flip rate | Mean score change | "
              "Flips gain/tie/loss | Unchanged gain/tie/loss | Adaptive rollouts, flip / unchanged |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def outcomes(group):
        return "/".join(str(group[key]) for key in ("gains", "ties", "losses"))
    for price, a in report["decision_flip_audit"].items():
        f, u = a["flipped"], a["unchanged"]
        allocation = " / ".join(f"{g['mean_adaptive_simulations']:.1f}" if g["replays"] else "—" for g in (f, u))
        lines.append(f"| {price} | {a['qualifying_decisions']} | {a['replays']} | {a['flip_rate']:.1%} | "
                     f"{a['mean_score_difference']:+.2f} | {outcomes(f)} | {outcomes(u)} | {allocation} |")
    lines += ["", f"The [single-map trace](single_map_trace.json) uses map {trace['map_seed']}, "
              f"planner seed {trace['planner_seed']}, and Greedy decision {trace['greedy_decision']} "
              "with zero-based numbering.", "",
              "The [full summary](summary.json) includes resource metrics, candidate and rollout "
              "distributions, affordability across route decisions, zero-variance rates among "
              "first batches, and the mean first-batch gap and variance by rollout count.", ""]
    return "\n".join(lines)
