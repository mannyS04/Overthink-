"""Compare development missions or replay the archived held-out evaluation."""
import argparse
from decimal import Decimal
import gzip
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
REPLAY_POLICIES = ("greedy", "fixed-20", "fixed-60", "fixed-200", "adaptive", "flat-belief", "posterior-mean")
PAIR_VIEW, GRID_VIEW = "Two rovers", "All seven"
ARCHIVE_NAMES = {"100": "100-map evaluation", "25": "25-map evaluation"}
ARCHIVES = {key: Path(__file__).parent / "results" / folder for key, folder in
            (("100", "week3-expanded-100"), ("25", "week3"))}
DEFAULT_ARCHIVE = "100"
DEVELOPMENT, HELD_OUT = "Development", "Held-out replay"
STOPS = {"cap": "Rollout cap reached", "threshold": "Batch VOI at or below threshold",
         "greedy": "Greedy waypoint selection",
         "reachable_sample": "Driving to a known sample", "sole_candidate": "Only one reachable frontier",
         "unaffordable": "Next batch would use the move reserve"}

BG, PANEL, INK, MUTED, LINE = "#101c26", "#1a2b37", "#edf3f5", "#acc0c9", "#374b58"
ACCENTS = ("#86d5ed", "#f0c779")
# Dim terrain is visible at startup. Camera memory uses the brighter shade.
TERRAIN = {Terrain.ROCKY: ("#48454a", "#a19398"), Terrain.CRATER: ("#534239", "#c39072"),
           Terrain.BASIN: ("#304852", "#72a4b6"), Terrain.FLAT: ("#424b39", "#a1ad82")}


class RoverRun:
    def __init__(self, mission, episode=None):
        self.mission = mission
        self.episode = episode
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
            if self.episode is not None:
                self.verify_finish()
            self.finished = True
            return
        self.trace = []
        self.frontiers = [w.cell for w in choices if not w.sample]
        self.posterior = self.rates()
        self.start_moves = mission.moves
        if self.episode is None:
            self.active, self.record = mission.choose_waypoint(choices, batch_trace=self.trace)
        else:
            self.active, self.record = self.archived_waypoint(choices)
        self.decisions += 1
        self.steps = mission.drive_steps(self.active)
        self.phase = "Waypoint selected"

    def archived_waypoint(self, choices):
        m = self.mission
        log = self.episode["decision_log"]
        if self.decisions >= len(log):
            raise ValueError("The archived mission ended before the reconstructed replay.")
        record = log[self.decisions]
        waypoint = next((w for w in choices if w.cell == tuple(record["waypoint"])), None)
        if (waypoint is None or m.position != tuple(record["position"])
                or m.battery != Decimal(str(record["battery_before"]))
                or len(choices) != record["candidate_count"]):
            raise ValueError(f"Replay differs from the archive at decision {self.decisions + 1}.")
        m.charge_planning(record["simulations_bought"] * m.planner.price)
        return waypoint, record

    def verify_finish(self):
        m = self.mission
        actual = dict(score=m.score, driving_battery=m.moves, planning_battery=float(m.planning_battery),
                      battery=float(m.battery), samples=len(m.collected), hazard_entries=m.hazard_entries,
                      observed=len(m.belief.observed), decisions=self.decisions, termination=self.phase)
        fields = [k for k, value in actual.items() if self.episode[k] != value]
        if fields or self.decisions != len(self.episode["decision_log"]):
            raise ValueError(f"Final replay differs from the archive ({', '.join(fields) or 'decision log'}).")


def new_runs(map_seed, planner_seed, price):
    if map_seed not in FROZEN["development_map_seeds"]:
        raise ValueError("Select a development map from 0 through 14.")
    if price not in map(Decimal, PRICES):
        raise ValueError("Select one of the four planning prices.")
    planners = [Planner(policy, price, planner_seed, FROZEN["adaptive_lambda"]) for policy in POLICIES]
    fixed = Mission(generate_map(map_seed), planners[0])
    return [RoverRun(fixed), RoverRun(fixed.fork(planners[1]))]


class ReplayArchive:
    def __init__(self, directory):
        self.directory = directory
        self.summary = json.loads((directory / "summary.json").read_text(encoding="utf8"))
        self.map_seeds = self.summary["map_seeds"]
        self.planner_seeds = self.summary["frozen"]["planner_seeds"]
        self.prices = self.summary["prices"]
        self.policies = tuple(dict.fromkeys(row["policy"] for row in self.summary["policy_metrics"]))
        if set(self.policies) != set(REPLAY_POLICIES):
            raise ValueError("The archive summary must describe all seven policies.")

    def price_label(self, price):
        label = next((p for p in self.prices if Decimal(p) == price), None)
        if label is None:
            raise ValueError("Select a planning price recorded in the archive.")
        return label

    def fixed_policy(self, price):
        return f"fixed-{self.summary['frozen']['fixed_budget_by_price'][self.price_label(price)]}"

    def policy_names(self, price):
        fixed = self.fixed_policy(price).title()
        threshold = self.summary["frozen"]["adaptive_lambda"]
        names = ("Greedy", "Fixed-20", "Fixed-60", "Fixed-200", f"Adaptive (λ = {threshold:g})",
                 f"Flat Belief ({fixed})", f"Posterior Mean ({fixed})")
        by_policy = dict(zip(REPLAY_POLICIES, names))
        return {policy: by_policy[policy] for policy in self.policies}

    def runs(self, map_seed, planner_seed, price, policies=None):
        if map_seed not in self.map_seeds or planner_seed not in self.planner_seeds:
            raise ValueError("Select a map and planner seed recorded in the archive.")
        label = self.price_label(price)
        path = self.directory / self.summary["block_directory"] / f"map-{map_seed}.json.gz"
        with gzip.open(path, "rt", encoding="utf8") as stream:
            episodes = [e for e in json.load(stream)["episodes"]
                        if e["planner_seed"] == planner_seed and e["price"] == label]
        by_policy = {e["policy"]: e for e in episodes}
        if len(episodes) != len(self.policies) or set(by_policy) != set(self.policies):
            raise ValueError("The archive must contain one episode for each of the seven policies.")
        frozen = self.summary["frozen"]
        fixed = self.fixed_policy(price)
        names = self.policy_names(price)
        if policies is None:
            policies = self.policies
        runs = []
        for policy in policies:
            episode = by_policy[policy]
            if episode["map_seed"] != map_seed:
                raise ValueError("The archived episode belongs to a different map.")
            flat = policy == "flat-belief"
            posterior = policy == "posterior-mean"
            planner = Planner(fixed if flat or posterior else policy, price, planner_seed,
                              frozen["adaptive_lambda"], flat_belief=flat, posterior_mean=posterior)
            runs.append(RoverRun(Mission(generate_map(map_seed), planner), episode))
        return [names[policy] for policy in policies], runs


def coord(cell):
    return f"({cell[0]},{cell[1]})"


def archived_estimates(record):
    lines = []
    for key, title in (("first_batch", "First batch"), ("final_estimates", "Final batch")):
        if record[key]:
            lines.extend((title, "Cell   Visits / mean / var"))
            lines.extend(f"{coord(s['cell'])}\n {s['visits']} / {s['mean']:.2f} / {s['variance']:.2f}"
                         for s in record[key])
    return lines


def label(parent, text="", *, size=10, color=INK, bold=False, bg=PANEL, **kw):
    return tk.Label(parent, text=text, bg=bg, fg=color, anchor="w",
                    font=("Segoe UI", size, "bold" if bold else "normal"), **kw)


class RoverPanel(tk.Frame):
    def __init__(self, parent, title, accent, *, select=None, archived=False):
        super().__init__(parent, bg=PANEL, padx=12, pady=10)
        self.accent = accent
        self.compact = select is not None
        self.archived = archived
        self.run = None
        self.displayed_trace = None
        header = tk.Frame(self, bg=PANEL)
        header.pack(fill="x")
        label(header, title, size=10 if self.compact else 16, color=accent, bold=True).pack(side="left")
        if self.compact:
            ttk.Button(header, text="Inspect", command=select).pack(side="right")
        self.phase = label(header, color=MUTED)
        if not self.compact:
            self.phase.pack(side="right")
        self.metrics = label(self, size=11, bold=True)
        self.metrics.pack(fill="x", pady=(5, 0))
        self.battery = label(self)
        self.battery.pack(fill="x", pady=(0, 6))
        footer = tk.Frame(self, bg=PANEL)
        footer.pack(side="bottom", fill="x")
        middle = tk.Frame(self, bg=PANEL)
        middle.pack(expand=True, fill="both")
        size = 145 if self.compact else 320
        self.map = tk.Canvas(middle, width=size, height=size, highlightthickness=0, bg=BG)
        self.map.pack(side="left", fill="both", expand=True)
        self.map.bind("<Configure>", lambda event: self.draw_map())
        if self.compact:
            self.map.bind("<Button-1>", lambda event: select())
            self.coverage = label(footer, color=MUTED, size=9)
            self.coverage.pack(fill="x")
            return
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
        label(sidebar, "Saved estimates" if archived else "Batch trace",
              color=accent, bold=True).pack(fill="x", pady=(10, 0))
        if not archived:
            label(sidebar, "Bought     Next VOI", size=9, color=MUTED).pack(fill="x")
        trace_area = tk.Frame(sidebar, bg=PANEL)
        trace_area.pack(fill="both", expand=True)
        self.batch = tk.Text(trace_area, bg=PANEL, fg=INK, relief="flat", highlightthickness=0,
                             width=26 if archived else 17, height=10, wrap="none",
                             font=("Consolas", 9), state="disabled")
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
        if self.compact:
            self.metrics.config(text=f"Score {m.score}  ·  Samples {len(m.collected)}  ·  Hazards {m.hazard_entries}")
            self.battery.config(text=f"Left {m.battery:g}  ·  Drive {m.moves}  ·  Plan {m.planning_battery:g}")
            self.coverage.config(text=f"Seen {len(m.belief.observed)}/{SIZE**2}  ·  " +
                                 (f"Waypoint {coord(run.active.cell)}" if run.active else run.phase))
            self.draw_map()
            return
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
            if self.archived:
                lines = archived_estimates(run.record) if run.record else []
            else:
                lines = [f"{b['bought']:>3}     {b['max_voi']:.4g}" for b in run.trace]
            self.batch.config(state="normal")
            self.batch.delete("1.0", "end")
            self.batch.insert("end", "\n".join(lines) or "—")
            self.batch.see("1.0" if self.archived else "end")
            self.batch.config(state="disabled")
            self.displayed_trace = run.trace
        threshold = m.planner.threshold * BATCH * m.planner.price
        self.value.config(text=f"Adaptive threshold   {m.planner.threshold:g} × {BATCH} × {m.planner.price:g} = {threshold:g} points"
                          if not self.archived or run.episode["policy"] == "adaptive" else "")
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
    def __init__(self, root, map_seed=2, planner_seed=0, price="0.010", *,
                 mode=DEVELOPMENT, archive=DEFAULT_ARCHIVE):
        self.root = root
        root.title("Rover comparison")
        root.configure(bg=BG)
        root.geometry("1230x700")
        root.minsize(940, 580)
        self.timer = None
        self.archive = None
        self.runs = []
        self.panels = []
        self.selected = 0
        self.pair = None
        self.grid_view = False
        self.replay_panels = False
        self.mode = tk.StringVar(root, mode)
        self.archive_name = tk.StringVar(root, ARCHIVE_NAMES[archive])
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
        mode_selector = ttk.Combobox(controls, textvariable=self.mode, values=(DEVELOPMENT, HELD_OUT),
                                     state="readonly", width=15)
        mode_selector.pack(side="left", padx=(0, 10))
        mode_selector.bind("<<ComboboxSelected>>", self.change_mode)
        for name, variable, options, state in (
                ("Map", self.map_seed, FROZEN["development_map_seeds"], "readonly"),
                ("Planner seed", self.seed, FROZEN["planner_seeds"], "normal"),
                ("Price", self.price, PRICES, "readonly")):
            label(controls, name, bg=BG, color=MUTED).pack(side="left", padx=(0, 4))
            selector = ttk.Combobox(controls, textvariable=variable, values=options, width=7, state=state)
            selector.pack(side="left", padx=(0, 12))
            selector.bind("<<ComboboxSelected>>", lambda event: self.reset())
            selector.bind("<Return>", lambda event: self.reset())
            if variable is self.map_seed:
                self.map_selector = selector
            elif variable is self.seed:
                self.seed_selector = selector
            else:
                self.price_selector = selector
        self.reset_button = ttk.Button(controls, text="Reset", command=self.reset)
        self.reset_button.pack(side="right")
        self.step_button = ttk.Button(controls, text="Step", command=self.step)
        self.step_button.pack(side="right", padx=5)
        self.play_button = ttk.Button(controls, text="Play", command=self.toggle)
        self.play_button.pack(side="right")
        self.replay_controls = tk.Frame(root, bg=BG, padx=16)
        label(self.replay_controls, "Archive", bg=BG, color=MUTED).pack(side="left", padx=(0, 4))
        self.archive_selector = ttk.Combobox(self.replay_controls, textvariable=self.archive_name,
                                             values=list(ARCHIVE_NAMES.values()), state="readonly", width=20)
        self.archive_selector.pack(side="left", padx=(0, 12))
        self.archive_selector.bind("<<ComboboxSelected>>", self.change_mode)
        self.view = tk.StringVar(root, PAIR_VIEW)
        view_selector = ttk.Combobox(self.replay_controls, textvariable=self.view,
                                     values=(PAIR_VIEW, GRID_VIEW), state="readonly", width=12)
        view_selector.pack(side="left", padx=(0, 12))
        view_selector.bind("<<ComboboxSelected>>", lambda event: self.reset())
        self.pair_controls = tk.Frame(self.replay_controls, bg=BG)
        self.policy_selectors = []
        for index, name in enumerate(("Left rover", "Right rover")):
            label(self.pair_controls, name, bg=BG, color=MUTED).pack(side="left", padx=(0, 4))
            selector = ttk.Combobox(self.pair_controls, state="readonly", width=28)
            selector.pack(side="left", padx=(0, 12))
            selector.bind("<<ComboboxSelected>>", lambda event, side=index: self.change_policy(side))
            self.policy_selectors.append(selector)
        self.area = area = tk.Frame(root, bg=BG, padx=10, pady=12)
        area.pack(fill="both", expand=True)
        label(root, "● Rover     ━ Driven route     ··· Planned route     □ Waypoint     ○ Frontier     ◆ Sample     ◇ Collected     × Hazard"
              "     |     Bright terrain = camera memory     Outline = current camera", bg=BG,
              color=MUTED, size=9, wraplength=920).pack(side="bottom", before=area, pady=(0, 6))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.change_mode()

    def fail(self, message):
        self.pause()
        self.status.config(text=message)
        self.step_button.state(["disabled"])
        self.play_button.state(["disabled"])

    def change_mode(self, event=None):
        self.pause()
        replay = self.mode.get() == HELD_OUT
        if replay:
            self.replay_controls.pack(fill="x", before=self.area, pady=(8, 0))
        else:
            self.replay_controls.pack_forget()
        if replay:
            key = next(key for key, name in ARCHIVE_NAMES.items() if name == self.archive_name.get())
            try:
                if self.archive is None or self.archive.directory != ARCHIVES[key]:
                    self.archive = ReplayArchive(ARCHIVES[key])
            except (OSError, ValueError, KeyError):
                self.archive = None
                self.fail(f"Replay · {self.archive_name.get()} unavailable. See README.md.")
                return
        maps = self.archive.map_seeds if replay else FROZEN["development_map_seeds"]
        seeds = self.archive.planner_seeds if replay else FROZEN["planner_seeds"]
        prices = self.archive.prices if replay else PRICES
        self.map_selector.config(values=maps)
        self.seed_selector.config(values=seeds, state="readonly" if replay else "normal")
        self.price_selector.config(values=prices)
        price = Decimal(self.price.get())
        self.price.set(next((p for p in prices if Decimal(p) == price), prices[0]))
        if self.map_seed.get() not in map(str, maps):
            self.map_seed.set(str(maps[0] if replay else 2))
        if replay and self.seed.get() not in map(str, seeds):
            self.seed.set(str(seeds[0]))
        self.reset()

    def change_policy(self, side):
        selected = self.policy_selectors[side].get()
        self.pair[side] = next(policy for policy, name in self.policy_labels.items() if name == selected)
        self.reset()

    def replay_policies(self, price, grid):
        self.policy_labels = self.archive.policy_names(price)
        if self.pair is None:
            self.pair = [self.archive.fixed_policy(price), "adaptive"]
        if grid:
            self.pair_controls.pack_forget()
            return self.archive.policies
        self.pair_controls.pack(side="left")
        for side, selector in enumerate(self.policy_selectors):
            selector.config(values=[name for policy, name in self.policy_labels.items()
                                    if policy != self.pair[1 - side]])
            selector.set(self.policy_labels[self.pair[side]])
        return self.pair

    def build_panels(self, names, replay, grid):
        for widget in self.area.winfo_children():
            widget.destroy()
        for col in range(4):
            visible = grid or col < 2
            self.area.columnconfigure(col, weight=int(visible), uniform="policy" if visible else "")
        for row in range(2):
            visible = grid or row == 0
            self.area.rowconfigure(row, weight=int(visible), uniform="row" if visible else "")
        self.panels = []
        self.names = names
        self.grid_view = grid
        self.replay_panels = replay
        self.selected = 0
        for index, name in enumerate(names):
            select = (lambda i=index: self.inspect(i)) if grid else None
            panel = RoverPanel(self.area, name, ACCENTS[index % len(ACCENTS)], select=select,
                               archived=replay)
            panel.grid(row=index // 4, column=index % 4, padx=4, pady=4, sticky="nsew")
            self.panels.append(panel)
        if grid:
            frame = tk.Frame(self.area, bg=PANEL, padx=8, pady=8)
            frame.grid(row=1, column=3, padx=4, pady=4, sticky="nsew")
            self.inspector_heading = label(frame, size=10, bold=True)
            self.inspector_heading.pack(fill="x")
            self.inspector = tk.Text(frame, width=22, height=10, wrap="word", bg=PANEL, fg=INK,
                                     relief="flat", font=("Segoe UI", 9), state="disabled")
            scroll = ttk.Scrollbar(frame, orient="vertical", command=self.inspector.yview)
            scroll.pack(side="right", fill="y")
            self.inspector.configure(yscrollcommand=scroll.set)
            self.inspector.pack(side="left", fill="both", expand=True)

    def inspect(self, index):
        self.selected = index
        run = self.runs[index]
        self.inspector_heading.config(text=self.names[index])
        rates = "   ".join(f"{kind.value} {rate:.1%}" for kind, rate in run.posterior.items())
        lines = [f"Camera {len(run.mission.belief.observed)} / {SIZE**2}",
                 ("Rates at decision" if run.record else "Initial rates") + "\n" + rates]
        if run.record:
            record = run.record
            lines.extend([f"Decision {run.decisions} · Waypoint {coord(record['waypoint'])}",
                          "Frontiers  " + (" ".join(map(coord, run.frontiers)) or "—"),
                          f"{record['simulations_bought']} rollouts · {STOPS[record['stop']]}"])
            if run.episode["policy"] == "adaptive":
                p = run.mission.planner
                lines.append(f"Adaptive threshold  {p.threshold * BATCH * p.price:g} points")
            lines.extend(archived_estimates(record))
        view = self.inspector.yview()[0]
        self.inspector.config(state="normal")
        self.inspector.delete("1.0", "end")
        self.inspector.insert("end", "\n".join(lines))
        self.inspector.yview_moveto(view)
        self.inspector.config(state="disabled")

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.config(text="Play")

    def reset(self):
        self.pause()
        try:
            settings = int(self.map_seed.get()), int(self.seed.get()), Decimal(self.price.get())
            replay = self.mode.get() == HELD_OUT
            grid = replay and self.view.get() == GRID_VIEW
            if replay:
                if self.archive is None:
                    raise ValueError(f"{self.archive_name.get()} archive unavailable. See README.md.")
                policies = self.replay_policies(settings[2], grid)
                names, self.runs = self.archive.runs(*settings, policies=policies)
            else:
                names = ["Fixed-200", f"Adaptive   λ = {FROZEN['adaptive_lambda']:g}"]
                self.runs = new_runs(*settings)
        except (OSError, ValueError, KeyError, EOFError, ArithmeticError) as exc:
            self.fail(f"Could not load run. {exc}")
            return
        if not self.panels or names != self.names or replay != self.replay_panels or grid != self.grid_view:
            self.build_panels(names, replay, grid)
        self.settings = settings
        source = f"Replay · {self.archive_name.get()}" if replay else "Live · Development"
        self.status.config(text=f"{source}   ·   Map {settings[0]}   ·   Planner seed {settings[1]}   ·   Price {settings[2]:g}")
        self.step_button.state(["!disabled"])
        self.play_button.state(["!disabled"])
        self.render()

    def render(self):
        for panel, run in zip(self.panels, self.runs):
            panel.render(run)
        if self.grid_view:
            self.inspect(self.selected)

    def advance(self):
        for name, run in zip(self.names, self.runs):
            try:
                run.step()
            except (ValueError, RuntimeError, KeyError) as exc:
                self.fail(f"{name} · {exc}")
                return False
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
    parser.add_argument("--held-out", action="store_true", help="open the archived held-out comparison")
    parser.add_argument("--archive", choices=ARCHIVES, default=DEFAULT_ARCHIVE,
                        help="held-out archive by map count (default: 100)")
    parser.add_argument("--seed", type=int, help="map seed")
    parser.add_argument("--planner-seed", type=int, default=0)
    parser.add_argument("--price", type=Decimal, default=Decimal("0.010"))
    args = parser.parse_args()
    if not args.price.is_finite() or (not args.held_out and args.price not in map(Decimal, PRICES)):
        parser.error("select a valid planning price")
    seed = args.seed if args.seed is not None else 2
    root = tk.Tk()
    Comparison(root, seed, args.planner_seed, str(args.price),
               mode=HELD_OUT if args.held_out else DEVELOPMENT, archive=args.archive)
    root.mainloop()


if __name__ == "__main__":
    main()
