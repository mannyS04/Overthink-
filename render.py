"""Draw maps as pictures, one page per grid size, with all four families on each page.

    python3 render.py                      # 10x10, 30x30 and 50x50
    python3 render.py --sizes 30 --seed 2  # another 30x30 page

This draws the maps only. It does not model how an agent moves.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from gridworld import FAMILIES, FREE, HAZARD, MapSpec, generate_map, neighbours

OUT_DIR = Path(__file__).parent / "maps"
COLOURS = ListedColormap(["#f7f5ef", "#33393f", "#e8833a"])     # free, wall, hazard
GREEN = "#1f7a4d"
GREY = "#555555"
BLUE = "#1b4f9c"


def in_ring(gmap, cell):
    """True if no side of the cell is free and at least one side is a hazard."""
    sides = [gmap.grid[r][c] for r, c in neighbours(gmap.size, cell)]
    return all(kind != FREE for kind in sides) and HAZARD in sides


def panel_inches(size):
    """Bigger grids get bigger panels, so their cells stay visible."""
    return 6.5 if size <= 10 else 10 if size <= 30 else 13


def draw(ax, gmap, title):
    n = gmap.size
    scale = panel_inches(n) / 6.5 * 10 / n      # marks follow the cell size
    ax.imshow(gmap.grid, cmap=COLOURS, vmin=0, vmax=2)
    ax.set_xticks([x - 0.5 for x in range(1, n)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, n)], minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=max(0.4, 1.5 * scale))
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for r, c in gmap.rewards:
        if in_ring(gmap, (r, c)):
            ax.plot(c, r, "o", markersize=26 * scale, color=GREEN)
        else:
            ax.text(c, r, "★", ha="center", va="center", fontsize=38 * scale, color=GREEN)
    for r, c in gmap.empty_rings:
        ax.plot(c, r, "o", markersize=18 * scale, markerfacecolor="none", color=GREY)
    ax.text(gmap.start[1], gmap.start[0], "S", ha="center", va="center",
            fontsize=30 * scale, fontweight="bold", color=BLUE)
    ax.set_title(title, fontsize=15)


def legend(fig):
    mark = lambda **kw: plt.Line2D([], [], linestyle="", **kw)
    items = [Patch(color="#f7f5ef", label="free"), Patch(color="#33393f", label="wall"),
             Patch(color="#e8833a", label="hazard"),
             mark(marker="*", color=GREEN, markersize=12, label="reward"),
             mark(marker="o", color=GREEN, markersize=10, label="reward in a ring"),
             mark(marker="o", markerfacecolor="none", color=GREY, markersize=9, label="empty ring"),
             mark(marker="$S$", color=BLUE, markersize=9, label="start")]
    fig.legend(handles=items, loc="lower center", ncol=len(items), frameon=False, fontsize=14)


def describe(gmap):
    return (f"{len(gmap.rewards)} rewards | bank {gmap.clock:.0f} | detour {gmap.detour:.0%}"
            f" | greedy {gmap.greedy:.0%} | hazards {gmap.route_hazards}")


def page(size, n_rewards, tightness, seed):
    side = panel_inches(size)
    fig, axes = plt.subplots(2, 2, figsize=(side * 2, side * 2 + 2.5))
    for ax, family in zip(axes.flat, FAMILIES):
        gmap = generate_map(MapSpec(family=family, size=size, n_rewards=n_rewards, tightness=tightness), seed)
        draw(ax, gmap, f"{family}, {size}x{size}, seed {seed}\n{describe(gmap)}")
    legend(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=4)
    path = OUT_DIR / f"maps_{size}x{size}_seed{seed}.png"
    fig.savefig(path, dpi=220 if size <= 10 else 160, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")      # stays sharp at any zoom
    plt.close(fig)
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Draw maps as pictures in the maps folder.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 30, 50], help="grid sizes (default 10 30 50)")
    parser.add_argument("--rewards", type=int, default=None, help="number of rewards (default 6 per 100 cells)")
    parser.add_argument("--seed", type=int, default=1, help="which maps (default 1)")
    parser.add_argument("--tightness", type=float, default=0.5, help="bank = tightness x open cells (default 0.5)")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    for size in args.sizes:
        page(size, args.rewards, args.tightness, args.seed)


if __name__ == "__main__":
    main()
