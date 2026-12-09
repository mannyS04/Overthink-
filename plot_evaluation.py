"""Render the held-out report as vector figures and PNG previews."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POLICIES = ("greedy", "fixed-20", "fixed-60", "fixed-200", "adaptive")
LABELS = {"greedy": "Greedy", "fixed-20": "Fixed-20", "fixed-60": "Fixed-60", "fixed-200": "Fixed-200",
          "adaptive": "Adaptive (λ = 16)", "flat-belief": "Flat belief", "posterior-mean": "Posterior mean"}
COLORS = {"greedy": "#596775", "fixed-20": "#0072B2", "fixed-60": "#009E73", "fixed-200": "#CC79A7",
          "adaptive": "#D55E00", "flat-belief": "#009E73", "posterior-mean": "#CC79A7"}
MARKERS = ("o", "s", "D", "^", "P")
INK, GRID = "#17283B", "#DCE3E9"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelcolor": INK,
        "text.color": INK, "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRID,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.7, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "week3",
    })


def prices_axis(ax, x, prices):
    ax.set_xticks(x, prices)
    ax.set_xlabel("Planning price (battery units per rollout)")


def title(fig, title_text, subtitle):
    fig.text(0.085, 0.962, title_text, fontsize=18, weight="bold", va="top")
    fig.text(0.085, 0.900, subtitle, fontsize=9.5, color="#526478", va="top")


def score_figure(report):
    prices = report["prices"]
    x = np.array([float(p) for p in prices])
    metrics = {(r["policy"], r["price"]): r for r in report["policy_metrics"]}
    fig, ax = plt.subplots(figsize=(8.4, 5.3))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.23, top=0.82)
    title(fig, "Mission score by planning price",
          f"Map-level means and 95% bootstrap intervals across {len(report['map_seeds'])} held-out maps")
    for policy, marker, offset in zip(POLICIES, MARKERS, np.linspace(-0.00046, 0.00046, 5)):
        group = [metrics[policy, p] for p in prices]
        y = np.array([r["mean_score"] for r in group])
        lo, hi = np.array([r["score_ci95"] for r in group]).T
        ax.errorbar(x + offset, y, yerr=[y-lo, hi-y], color=COLORS[policy], marker=marker,
                    linewidth=1.7, elinewidth=0.85, capsize=2.3, markersize=5, label=LABELS[policy])
    prices_axis(ax, x, prices)
    ax.set_ylabel("Final mission score (points)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), columnspacing=1.3)
    return fig


def battery_figure(report):
    prices = report["prices"]
    metrics = {(r["policy"], r["price"]): r for r in report["policy_metrics"]}
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 5.4), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.29, top=0.77, wspace=0.22)
    title(fig, "How the rover spends its battery", "Mean units per episode by policy and planning price")
    abbreviations = ("Greedy", "F20", "F60", "F200", "Adaptive")
    x = np.arange(len(POLICIES))
    colors = ("#0072B2", "#E69F00", "#DCE3E9")
    for ax, price in zip(axes, prices):
        ax.set_title(f"Price {price}", pad=9)
        group = [metrics[policy, price] for policy in POLICIES]
        driving = np.array([m["mean_driving_battery"] for m in group])
        planning = np.array([m["mean_planning_battery"] for m in group])
        remaining = [m["mean_battery"] for m in group]
        ax.bar(x, driving, 0.72, color=colors[0], label="Driving")
        ax.bar(x, planning, 0.72, bottom=driving, color=colors[1], label="Planning")
        ax.bar(x, remaining, 0.72, bottom=driving+planning, color=colors[2], label="Remaining")
        for i, value in enumerate(planning):
            if value >= 6:
                ax.text(i, driving[i]+value/2, f"{value:.0f}", ha="center", va="center", fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_xticks(x, abbreviations, rotation=38, ha="right")
    axes[0].set_ylabel("Battery units (100 at mission start)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 0.055))
    return fig


def belief_figure(report):
    prices = report["prices"]
    x = np.arange(len(prices))
    metrics = {(r["policy"], r["price"]): r for r in report["policy_metrics"]}
    comparison = {(r["price"], r["comparator"]): r for r in report["paired_score_differences"]}
    fixed = report["frozen"]["fixed_budget_by_price"]
    fig, (scores, differences) = plt.subplots(1, 2, figsize=(10.6, 5.25))
    fig.subplots_adjust(left=0.087, right=0.96, bottom=0.265, top=0.78, wspace=0.29)
    title(fig, "Belief model and held-out score",
          "Fixed-200 at zero price and Fixed-20 at positive prices. Error bars show 95% map bootstrap intervals.")
    labels = ("Full Bayesian", "Flat belief", "Posterior mean")
    colors = ("#0072B2", COLORS["flat-belief"], COLORS["posterior-mean"])
    for policy, label, color, marker, offset in zip(
            ("bayes", "flat-belief", "posterior-mean"), labels, colors, MARKERS, (-0.16, 0, 0.16)):
        group = [metrics[f"fixed-{fixed[p]}" if policy == "bayes" else policy, p] for p in prices]
        y = np.array([m["mean_score"] for m in group])
        lo, hi = np.array([m["score_ci95"] for m in group]).T
        scores.errorbar(x+offset, y, yerr=[y-lo, hi-y], marker=marker, color=color, capsize=2.5,
                        linewidth=1.55, elinewidth=0.9, label=label)
    for policy, color, marker, offset in zip(("flat-belief", "posterior-mean"), colors[1:], MARKERS[1:], (-0.1, 0.1)):
        group = [comparison[p, policy] for p in prices]
        y = np.array([m["mean_difference"] for m in group])
        lo = np.array([m["ci95_lower"] for m in group])
        hi = np.array([m["ci95_upper"] for m in group])
        differences.errorbar(x+offset, y, yerr=[y-lo, hi-y], marker=marker, color=color,
                             capsize=2.5, linewidth=1.55, elinewidth=0.9)
    differences.axhline(0, color="#738498", linewidth=1, linestyle="--")
    scores.set_title("A   Mission scores", loc="left")
    differences.set_title("B   Within-map score differences", loc="left")
    scores.set_ylabel("Final mission score (points)")
    differences.set_ylabel("Full Bayesian minus ablation (points)")
    for ax in (scores, differences):
        prices_axis(ax, x, prices)
    handles, legend_labels = scores.get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 0.08))
    return fig


def audit_figure(report):
    prices = report["prices"]
    records = [report["decision_flip_audit"][p] for p in prices]
    x = np.arange(len(prices))
    colors = ("#0072B2", "#D55E00")
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.45))
    fig.subplots_adjust(left=0.09, right=0.95, top=0.83, bottom=0.17, hspace=0.60, wspace=0.28)
    title(fig, "What changes between 20 and 200 rollouts?",
          "Eligible Greedy decisions on held-out maps, with five replay seeds per decision")
    frequency, allocation, changes, outcomes = axes.flat
    percentages = [100*r["flip_rate"] for r in records]
    frequency.bar(x, percentages, 0.51, color="#0072B2")
    frequency.set_ylim(0, max(percentages)*1.30)
    for i, (value, r) in enumerate(zip(percentages, records)):
        frequency.text(i, value + max(percentages)*0.045, f"{value:.1f}%\nn={r['qualifying_decisions']}",
                       ha="center", fontsize=8)
    frequency.set_ylabel("Waypoint flips (%)")
    frequency.set_title("A   Flip rate and qualifying decisions", loc="left")
    allocation.set_title("B   Adaptive planning effort", loc="left")
    changes.set_title("C   Final score after the branch", loc="left")
    outcomes.set_title("D   Gain or loss after a flip", loc="left")
    outcomes.axhline(0, color="#738498", linewidth=1)
    changes.axhline(0, color="#738498", linewidth=1)
    for key, label, color, marker, offset in zip(("flipped", "unchanged"),
                                                ("Flipped", "Unchanged"), colors, ("o", "s"), (-0.13, 0.13)):
        allocation.plot(x+offset, [r[key]["mean_adaptive_simulations"] for r in records],
                        color=color, marker=marker, linewidth=1.6, label=label)
        changes.plot(x+offset, [r[key]["mean_score_difference"] for r in records],
                     color=color, marker=marker, linewidth=1.6)
    gains = [100*r["flipped"]["gains"]/max(1, r["flipped"]["replays"]) for r in records]
    losses = [100*r["flipped"]["losses"]/max(1, r["flipped"]["replays"]) for r in records]
    outcomes.bar(x, gains, 0.51, color="#009E73", label="Gain")
    outcomes.bar(x, -np.asarray(losses), 0.51, color="#CC79A7", label="Loss")
    outcomes.legend(ncols=2, fontsize=8, loc="lower left", bbox_to_anchor=(0, -0.54))
    allocation.set_ylabel("Mean rollouts bought")
    changes.set_ylabel("Mean score change (200 − 20)")
    outcomes.set_ylabel("Share of flipped replays (%)")
    for ax in axes.flat:
        prices_axis(ax, x, prices)
    handles, labels = allocation.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc="lower left", bbox_to_anchor=(0.083, 0.046))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path, default=Path("results/week3/summary.json"))
    args = parser.parse_args()
    report = json.loads(args.summary.read_text(encoding="utf8"))
    output = args.summary.parent / "plots"
    output.mkdir(exist_ok=True)
    style()
    for filename, render in (("mission_score", score_figure), ("battery_breakdown", battery_figure),
                             ("belief_ablation", belief_figure), ("decision_flip", audit_figure)):
        figure = render(report)
        for extension in ("pdf", "svg", "png"):
            figure.savefig(output / f"{filename}.{extension}", dpi=180, facecolor="white")
        plt.close(figure)
    print(f"Four figures saved as PDF, SVG and PNG to {output}")


if __name__ == "__main__":
    main()
