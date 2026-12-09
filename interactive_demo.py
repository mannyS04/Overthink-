"""Step two real rover missions side by side on a development map."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from gridworld import Feature, SIZE, Terrain, generate_map
from navigation import candidates, distance
from planner import BATCH, Planner
from simulation import Mission

FROZEN = json.loads((Path(__file__).parent / "calibration/frozen_settings.json").read_text())
PRICES = ("0", "0.005", "0.010", "0.025")
POLICIES = ("fixed-200", "adaptive")
STOPS = {"cap": "Rollout cap reached", "threshold": "Batch VOI at or below threshold",
         "reachable_sample": "Driving to a known sample", "sole_candidate": "Only one reachable frontier",
         "unaffordable": "Next batch would use the move reserve"}

BG, PANEL, INK, MUTED, LINE = "#101c26", "#1a2b37", "#edf3f5", "#acc0c9", "#374b58"
ACCENTS = ("#86d5ed", "#f0c779")
# Dim terrain is visible at startup. Camera memory uses the brighter shade.
TERRAIN = {Terrain.ROCKY: ("#48454a", "#a19398"), Terrain.CRATER: ("#534239", "#c39072"),
           Terrain.BASIN: ("#304852", "#72a4b6"), Terrain.FLAT: ("#424b39", "#a1ad82")}


class RoverRun:
    def __init__(self, mission):
        self.mission = mission
        self.route = [mission.position]
        self.active = None
        self.steps = iter(())
        self.record = None
        self.frontiers = []
        self.trace = []
        self.posterior = self.rates()
        self.start_moves = mission.moves
        self.decisions = 0
        self.phase = "Initial reading"
        self.finished = False

    def rates(self):
        return {kind: rate.mean for kind, rate in self.mission.belief.rates.items()}

    def step(self):
        if self.finished:
            return
        cell = next(self.steps, None)
        if cell is not None:
            self.route.append(cell)
            self.phase = "Driving"
            return
        mission = self.mission
        self.active = None
        choices = candidates(mission.position, mission.battery, mission.belief, mission.collected)
        if mission.battery < 1 or not choices:
            self.phase = "battery exhausted" if mission.battery < 1 else "no reachable candidates"
            self.finished = True
            return
        self.trace = []
        self.frontiers = [w.cell for w in choices if not w.sample]
        self.posterior = self.rates()
        self.start_moves = mission.moves
        self.active, self.record = mission.choose_waypoint(choices, batch_trace=self.trace)
        self.decisions += 1
        self.steps = mission.drive_steps(self.active)
        self.phase = "Waypoint selected"


def new_runs(map_seed, planner_seed, price):
    if map_seed not in FROZEN["development_map_seeds"]:
        raise ValueError("Select a development map from 0 through 14.")
    if price not in map(Decimal, PRICES):
        raise ValueError("Select one of the four planning prices.")
    planners = [Planner(policy, price, planner_seed, FROZEN["adaptive_lambda"]) for policy in POLICIES]
    fixed = Mission(generate_map(map_seed), planners[0])
    return [RoverRun(fixed), RoverRun(fixed.fork(planners[1]))]


def coord(cell):
    return f"({cell[0]},{cell[1]})"


def label(parent, text="", *, size=10, color=INK, bold=False, bg=PANEL, **kw):
    return tk.Label(parent, text=text, bg=bg, fg=color, anchor="w",
                    font=("Segoe UI", size, "bold" if bold else "normal"), **kw)


class RoverPanel(tk.Frame):
    def __init__(self, parent, title, accent):
        super().__init__(parent, bg=PANEL, padx=12, pady=10)
        self.accent = accent
        self.run = None
        self.displayed_trace = None
        header = tk.Frame(self, bg=PANEL)
        header.pack(fill="x")
        label(header, title, size=16, color=accent, bold=True).pack(side="left")
        self.phase = label(header, color=MUTED)
        self.phase.pack(side="right")
        self.metrics = label(self, size=11, bold=True)
        self.metrics.pack(fill="x", pady=(5, 0))
        self.battery = label(self)
        self.battery.pack(fill="x", pady=(0, 6))
        footer = tk.Frame(self, bg=PANEL)
        footer.pack(side="bottom", fill="x")
        middle = tk.Frame(self, bg=PANEL)
        middle.pack(expand=True, fill="both")
        self.map = tk.Canvas(middle, width=320, height=320, highlightthickness=0, bg=BG)
        self.map.pack(side="left", fill="both", expand=True)
        self.map.bind("<Configure>", lambda event: self.draw_map())
        sidebar = tk.Frame(middle, bg=PANEL, padx=8)
        sidebar.pack(side="right", fill="y")
        label(sidebar, "Safe-cell rates", color=accent, bold=True).pack(fill="x")
        label(sidebar, "At route decision", size=9, color=MUTED).pack(fill="x")
        self.rate_labels = {}
        for kind in Terrain:
            line = tk.Frame(sidebar, bg=PANEL)
            line.pack(fill="x", pady=1)
            label(line, "■", color=TERRAIN[kind][1]).pack(side="left")
            label(line, kind.value).pack(side="left")
            self.rate_labels[kind] = label(line)
            self.rate_labels[kind].pack(side="right")
        label(sidebar, "Batch trace", color=accent, bold=True).pack(fill="x", pady=(10, 0))
        label(sidebar, "Bought     Next VOI", size=9, color=MUTED).pack(fill="x")
        trace_area = tk.Frame(sidebar, bg=PANEL)
        trace_area.pack(fill="both", expand=True)
        self.batch = tk.Text(trace_area, bg=PANEL, fg=INK, relief="flat", highlightthickness=0,
                             width=17, height=10, wrap="none", font=("Consolas", 9), state="disabled")
        scroll = ttk.Scrollbar(trace_area, orient="vertical", command=self.batch.yview)
        scroll.pack(side="right", fill="y")
        self.batch.configure(yscrollcommand=scroll.set)
        self.batch.pack(side="left", fill="both", expand=True)
        self.coverage = label(footer, color=MUTED)
        self.coverage.pack(fill="x", pady=(4, 0))
        self.decision = label(footer, bold=True)
        self.decision.pack(fill="x", pady=(7, 0))
        self.targets = label(footer, size=9)
        self.targets.pack(fill="x")
        self.reason = label(footer, size=10)
        self.reason.pack(fill="x")
        self.value = label(footer, size=9, color=accent)
        self.value.pack(fill="x")

    def render(self, run):
        self.run = run
        m = run.mission
        self.phase.config(text=run.phase)
        self.metrics.config(text=f"Score  {m.score}     Samples  {len(m.collected)}     Hazard entries  {m.hazard_entries}")
        self.battery.config(text=f"Battery  {m.battery:g} left     Driving  {m.moves}     Planning  {m.planning_battery:g}")
        self.coverage.config(text=f"Camera memory  {len(m.belief.observed)} / {SIZE**2} cells      Rover  {coord(m.position)}")
        for kind, widget in self.rate_labels.items():
            widget.config(text=f"{run.posterior[kind]:.1%}")
        self.decision.config(text=f"Decision {run.decisions}   ·   Waypoint {coord(run.record['waypoint'])}"
                             if run.record else "Awaiting first decision")
        self.targets.config(text="Frontier candidates   " + ("  ".join(map(coord, run.frontiers)) or "—"))
        self.reason.config(text=f"{run.record['simulations_bought']} rollouts   ·   {STOPS[run.record['stop']]}"
                           if run.record else "0 rollouts")
        if run.trace is not self.displayed_trace:
            self.batch.config(state="normal")
            self.batch.delete("1.0", "end")
            self.batch.insert("end", "\n".join(f"{b['bought']:>3}     {b['max_voi']:.4g}" for b in run.trace) or "—")
            self.batch.see("end")
            self.batch.config(state="disabled")
            self.displayed_trace = run.trace
        threshold = m.planner.threshold * BATCH * m.planner.price
        self.value.config(text=f"Adaptive threshold   {m.planner.threshold:g} × {BATCH} × {m.planner.price:g} = {threshold:g} points")
        self.draw_map()

    def draw_map(self):
        if self.run is None:
            return
        c, run = self.map, self.run
        m = run.mission
        width, height = c.winfo_width(), c.winfo_height()
        unit = (min(width, height)-8) / SIZE
        if unit < 1:
            return
        x0, y0 = (width - SIZE*unit)/2, (height - SIZE*unit)/2
        c.delete("all")

        def center(cell):
            r, col = cell
            return x0+(col+0.5)*unit, y0+(r+0.5)*unit

        def line_path(path, **style):
            if len(path) > 1:
                c.create_line([n for p in path for n in center(p)], **style)

        for r, row in enumerate(m.belief.terrain):
            for col, kind in enumerate(row):
                x, y = x0+col*unit, y0+r*unit
                color = TERRAIN[kind][(r, col) in m.belief.observed]
                c.create_rectangle(x, y, x+unit, y+unit, fill=color, outline=BG, width=0.5)
        line_path(run.route, fill=self.accent, width=2)
        if run.active:
            path = run.active.route.path
            traveled = m.moves - run.start_moves
            line_path([m.position, *path[traveled:]], fill="white", dash=(2, 2), width=2)
        for cell, feature in m.belief.observed.items():
            x, y = center(cell)
            d = unit*0.26
            if feature == Feature.SAMPLE:
                collected = cell in m.collected
                c.create_polygon(x, y-d, x+d, y, x, y+d, x-d, y,
                                 fill="" if collected else "#ffef94", outline=BG)
            elif feature == Feature.HAZARD:
                c.create_line(x-d,y-d,x+d,y+d,fill="#70251e",width=2)
                c.create_line(x-d,y+d,x+d,y-d,fill="#70251e",width=2)
            if distance(cell, m.position) <= 2:
                # Draw just the perimeter of the clipped Manhattan footprint.
                left, top = x-unit/2, y-unit/2
                r, col = cell
                for other, edge in (((r-1,col),(0,0,1,0)), ((r+1,col),(0,1,1,1)),
                                    ((r,col-1),(0,0,0,1)), ((r,col+1),(1,0,1,1))):
                    if min(other) < 0 or max(other) >= SIZE or distance(other, m.position) > 2:
                        a,b,e,f = edge
                        c.create_line(left+a*unit,top+b*unit,left+e*unit,top+f*unit,fill="#e0ece9")
        if run.active:
            for cell in run.frontiers:
                x,y = center(cell)
                d = unit*0.39
                c.create_oval(x-d,y-d,x+d,y+d,outline="#ceecec",width=1)
            x,y = center(run.active.cell)
            d = unit*0.45
            c.create_rectangle(x-d,y-d,x+d,y+d,outline="white",width=2)
        x,y = center(m.position)
        d = unit*0.34
        c.create_oval(x-d,y-d,x+d,y+d,fill=self.accent,outline=BG,width=2)

class Comparison:
    def __init__(self, root, map_seed=2, planner_seed=0, price="0.010"):
        self.root = root
        root.title("Rover comparison")
        root.configure(bg=BG)
        root.geometry("1230x700")
        root.minsize(940, 580)
        self.timer = None
        self.map_seed = tk.StringVar(root, str(map_seed))
        self.seed = tk.StringVar(root, str(planner_seed))
        self.price = tk.StringVar(root, price)
        bar = tk.Frame(root, bg=BG, padx=16, pady=10)
        bar.pack(fill="x")
        label(bar, "Rover comparison", size=20, bold=True, bg=BG).pack(side="left")
        self.status = label(bar, bg=BG, color=MUTED)
        self.status.pack(side="right")
        controls = tk.Frame(root, bg=BG, padx=16)
        controls.pack(fill="x")
        for name, variable, options, state in (
                ("Development map", self.map_seed, FROZEN["development_map_seeds"], "readonly"),
                ("Planner seed", self.seed, FROZEN["planner_seeds"], "normal"),
                ("Price", self.price, PRICES, "readonly")):
            label(controls, name, bg=BG, color=MUTED).pack(side="left", padx=(0, 4))
            selector = ttk.Combobox(controls, textvariable=variable, values=options, width=7, state=state)
            selector.pack(side="left", padx=(0, 12))
            selector.bind("<<ComboboxSelected>>", lambda event: self.reset())
            selector.bind("<Return>", lambda event: self.reset())
        self.reset_button = ttk.Button(controls, text="Reset", command=self.reset)
        self.reset_button.pack(side="right")
        self.step_button = ttk.Button(controls, text="Step", command=self.step)
        self.step_button.pack(side="right", padx=5)
        self.play_button = ttk.Button(controls, text="Play", command=self.toggle)
        self.play_button.pack(side="right")
        area = tk.Frame(root, bg=BG, padx=10, pady=12)
        area.pack(fill="both", expand=True)
        self.panels = []
        for col, (name, accent) in enumerate(zip(("Fixed-200", f"Adaptive   λ = {FROZEN['adaptive_lambda']:g}"), ACCENTS)):
            area.columnconfigure(col, weight=1, uniform="policy")
            panel = RoverPanel(area, name, accent)
            panel.grid(row=0, column=col, padx=4, sticky="nsew")
            self.panels.append(panel)
        area.rowconfigure(0, weight=1)
        label(root, "● Rover     ━ Driven route     ··· Planned route     □ Waypoint     ○ Frontier     ◆ Sample     ◇ Collected     × Hazard"
              "     |     Bright terrain = camera memory     Outline = current camera", bg=BG,
              color=MUTED, size=9, wraplength=920).pack(side="bottom", before=area, pady=(0, 6))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.reset()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.config(text="Play")

    def reset(self):
        self.pause()
        try:
            settings = int(self.map_seed.get()), int(self.seed.get()), Decimal(self.price.get())
            self.runs = new_runs(*settings)
        except (ValueError, ArithmeticError):
            self.status.config(text="Choose a development map, an integer planner seed and a listed price.")
            return
        self.settings = settings
        self.status.config(text=f"Map {settings[0]}   ·   Planner seed {settings[1]}   ·   Price {settings[2]:g}")
        self.step_button.state(["!disabled"])
        self.play_button.state(["!disabled"])
        self.render()

    def render(self):
        for panel, run in zip(self.panels, self.runs):
            panel.render(run)

    def advance(self):
        for run in self.runs:
            run.step()
        self.render()
        if all(run.finished for run in self.runs):
            self.pause()
            self.step_button.state(["disabled"])
            self.play_button.state(["disabled"])
            return False
        return True

    def step(self):
        self.pause()
        self.advance()

    def tick(self):
        self.timer = None
        if self.advance():
            self.timer = self.root.after(240, self.tick)

    def toggle(self):
        if self.timer is not None:
            self.pause()
        else:
            self.play_button.config(text="Pause")
            self.tick()

    def close(self):
        self.pause()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=FROZEN["development_map_seeds"], default=2)
    parser.add_argument("--planner-seed", type=int, default=0)
    parser.add_argument("--price", type=Decimal, choices=[Decimal(p) for p in PRICES], default=Decimal("0.010"))
    args = parser.parse_args()
    root = tk.Tk()
    Comparison(root, args.seed, args.planner_seed, next(p for p in PRICES if Decimal(p) == args.price))
    root.mainloop()


if __name__ == "__main__":
    main()
