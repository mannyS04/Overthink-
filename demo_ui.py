"""Autonomous rover comparison window using only the Python standard library.

Importing this module does not create a window. Search runs on a worker thread;
Tk only renders completed snapshots on its main thread. The planning animation
is explicitly a replay of statistics produced by the actual search.
"""

from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk


BG = "#101827"
PANEL = "#182438"
TEXT = "#e8eef7"
MUTED = "#9eafc7"
HIDDEN = "#26344a"
FREE = "#eeeade"
WALL = "#526074"
HAZARD = "#eb9144"
TARGET = "#3bcb83"
ROVER = "#56d9ef"
PLANNING = "#b39bff"
MOVEMENT = "#6daaff"
REMAINING = "#41bda8"


def probability_color(probability):
    """A fixed color scale, so changing probabilities are visually comparable."""
    amount = min(1.0, max(0.0, probability) * 6.0)
    low, high = (38, 52, 74), (63, 136, 194)
    rgb = [round(a + (b - a) * amount) for a, b in zip(low, high)]
    return "#" + "".join(f"{value:02x}" for value in rgb)


def _window_size(screen_width, screen_height):
    """Leave room for the title bar, taskbar, and desktop at the current DPI."""
    return min(1440, max(1, screen_width - 48)), min(960, max(1, screen_height - 90))


def _episode_frame(episode):
    """Take an immutable display snapshot; never pass a live belief to Tk."""
    if episode.frames:
        return deepcopy(episode.frames[-1])
    belief = episode.belief
    return {
        "label": episode.label,
        "step": 0,
        "pos": list(belief.pos),
        "time_left": belief.time_left,
        "score": belief.score,
        "discovered": [list(cell) for cell in sorted(belief.discovered)],
        "collected": [list(cell) for cell in sorted(belief.collected)],
        "terrain": [{"cell": list(cell), "kind": kind}
                    for cell, kind in sorted(belief.terrain.items())],
        "probabilities": belief.target_probabilities(),
        "path": [list(cell) for cell in episode.path],
        "movement_energy": episode.movement_energy,
        "planning_energy": episode.planning_energy,
        "simulations": 0,
        "initial_battery": episode.initial_battery,
        "done": episode.finished,
        "end_reason": episode.stop_reason,
        "decision": {},
    }


def _search_progress(frame):
    """Finished agents retain their last decision but never replay it again."""
    if not frame.get("new_decision", True):
        return []
    return (frame.get("decision") or {}).get("progress", [])


class DemoApp:
    """Run and display autonomous matched-map episodes.

    Public controls start(), pause(), step(), restart(), export_results(path),
    and close() can also be driven by an automated smoke test. frames contains
    the last displayed state; no planning code reads these display snapshots.
    """

    def __init__(self, root, config, export_path=None, session_factory=None, autostart=True):
        if session_factory is None:
            from simulation import ComparisonSession
            session_factory = ComparisonSession
        self.root = root
        self.config = config
        self.export_path = Path(export_path) if export_path else None
        self._session_factory = session_factory
        self._jobs = queue.Queue()
        self._messages = queue.Queue()
        self._stop = threading.Event()
        self._generation = 0
        self._worker_generation = [0]
        self._closed = False
        self._running = autostart
        self._busy = False
        self._initialized = False
        self._finished = False
        self._single_step = False
        self._pending_frames = None
        self._planning = []
        self._animation_step = 0
        self._animation_total = 0
        self._animation_next = 0.0
        self._next_decision = 0.0
        self.frames = []
        self.last_error = None
        self.last_export = None
        self._cards = []

        self.root.title("When Does Planning Pay Off? | Rover lab")
        width, height = _window_size(self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        self.root.geometry(f"{width}x{height}+16+16")
        self.root.minsize(min(1060, width), min(720, height))
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_layout()
        self._thread = threading.Thread(target=DemoApp._worker,
                                        args=(self._jobs, self._messages, self._stop, self._worker_generation),
                                        name="rover-simulation", daemon=True)
        self._thread.start()
        self.restart(read_controls=False)
        self._poll_after = self.root.after(25, self._poll)

    @property
    def initialized(self):
        return self._initialized

    @property
    def busy(self):
        return self._busy or self._pending_frames is not None

    @property
    def running(self):
        return self._running

    @property
    def finished(self):
        return self._finished and self._pending_frames is None

    def _build_layout(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Rover.TButton", font=("Segoe UI", 10), padding=(12, 7))
        style.configure("Rover.TCheckbutton", background=BG, foreground=TEXT,
                        font=("Segoe UI", 10))
        style.map("Rover.TCheckbutton", background=[("active", BG)])
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=22, pady=(16, 8))
        tk.Label(header, text="WHEN DOES PLANNING PAY OFF?", bg=BG, fg=TEXT,
                 font=("Segoe UI", 23, "bold")).pack(anchor="w")
        self.subtitle = tk.StringVar(value="Autonomous rover missions on the same map and battery")
        tk.Label(header, textvariable=self.subtitle, bg=BG, fg=MUTED,
                 font=("Segoe UI", 11)).pack(anchor="w", pady=(2, 0))

        controls = tk.Frame(self.root, bg=BG)
        controls.pack(fill="x", padx=22, pady=(4, 6))
        self.play_button = ttk.Button(controls, text="Pause", command=self._toggle_running,
                                      style="Rover.TButton")
        self.play_button.pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Step", command=self.step,
                   style="Rover.TButton").pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Restart / Apply", command=self.restart,
                   style="Rover.TButton").pack(side="left", padx=(0, 16))
        self.family = tk.StringVar(value=self.config.family)
        self.seed = tk.StringVar(value=str(self.config.seed))
        self.price = tk.StringVar(value=str(self.config.sim_price))
        self._control_label(controls, "Map")
        ttk.Combobox(controls, textvariable=self.family,
                     values=("scattered", "rooms", "guarded", "decoy"),
                     width=11, state="readonly").pack(side="left", padx=(4, 12))
        self._control_label(controls, "Seed")
        ttk.Spinbox(controls, textvariable=self.seed, from_=0, to=999999,
                    width=7).pack(side="left", padx=(4, 12))
        self._control_label(controls, "Energy / sim")
        ttk.Entry(controls, textvariable=self.price, width=7).pack(side="left", padx=(4, 12))
        ttk.Button(controls, text="Export JSON", command=self.export_results,
                   style="Rover.TButton").pack(side="right")

        options = tk.Frame(self.root, bg=BG)
        options.pack(fill="x", padx=22, pady=(0, 9))
        self.heatmap = tk.BooleanVar(value=True)
        self.ghosts = tk.BooleanVar(value=False)
        ttk.Checkbutton(options, text="Target belief heatmap", variable=self.heatmap,
                        command=self.render_now, style="Rover.TCheckbutton").pack(side="left")
        ttk.Checkbutton(options, text="Hypothetical search paths", variable=self.ghosts,
                        command=self.render_now, style="Rover.TCheckbutton").pack(side="left", padx=18)
        self._control_label(options, "Playback speed")
        self.speed = tk.DoubleVar(value=2.0)
        ttk.Scale(options, from_=0.5, to=8.0, variable=self.speed,
                  length=145).pack(side="left", padx=8)
        tk.Label(options, text="Search statistics replay actual completed simulations",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(side="right")

        self.grid = tk.Frame(self.root, bg=BG)
        self.grid.pack(fill="both", expand=True, padx=16, pady=0)
        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=22, pady=(7, 12))
        self.status = tk.StringVar(value="Preparing matched missions...")
        tk.Label(footer, textvariable=self.status, bg=BG, fg=TEXT,
                 font=("Segoe UI", 10), anchor="w").pack(fill="x")
        tk.Label(footer,
                 text="Cyan: rover   Green: target   Orange: hazard   Gray: wall   "
                      "Blue: target probability   Dotted purple: hypothetical path",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(5, 0))

    @staticmethod
    def _control_label(parent, text):
        tk.Label(parent, text=text, bg=BG, fg=MUTED,
                 font=("Segoe UI", 10)).pack(side="left")

    def _make_cards(self, labels):
        for child in self.grid.winfo_children():
            child.destroy()
        self._cards = []
        columns = 1 if len(labels) == 1 else 2
        rows = math.ceil(len(labels) / columns)
        for row in range(rows):
            self.grid.rowconfigure(row, weight=1, uniform="agents")
        for column in range(columns):
            self.grid.columnconfigure(column, weight=1, uniform="agents")
        for index, label in enumerate(labels):
            card = tk.Frame(self.grid, bg=PANEL, highlightbackground="#2b3d56", highlightthickness=1)
            card.grid(row=index // columns, column=index % columns, sticky="nsew", padx=6, pady=6)
            canvas = tk.Canvas(card, bg=PANEL, highlightthickness=0, width=660, height=340)
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", lambda event, i=index: self._draw_panel(i))
            self._cards.append(canvas)
            canvas.create_text(20, 20, text=label, anchor="nw", fill=TEXT,
                               font=("Segoe UI", 15, "bold"))

    def start(self):
        if self._closed or self.finished:
            return
        self._running = True
        self._single_step = False
        self._update_play_button()

    def pause(self):
        self._running = False
        self._single_step = False
        self._update_play_button()

    def _toggle_running(self):
        self.pause() if self._running else self.start()

    def step(self):
        if self._closed or not self._initialized or self.finished:
            return
        self.pause()
        if self._pending_frames is not None:
            self._finish_animation()
        elif not self._busy:
            self._single_step = True
            self._request_advance()

    def restart(self, read_controls=True):
        if self._closed:
            return
        if read_controls:
            try:
                seed = int(self.seed.get())
                price = float(self.price.get())
                if not math.isfinite(price) or price < 0:
                    raise ValueError("energy per simulation must be finite and nonnegative")
                self.config = replace(self.config, family=self.family.get(), seed=seed, sim_price=price)
            except (TypeError, ValueError) as error:
                self.status.set(f"Settings need attention: {error}")
                return
        self._generation += 1
        self._worker_generation[0] = self._generation
        self._busy = True
        self._initialized = False
        self._finished = False
        self._single_step = False
        self._pending_frames = None
        self._planning = []
        self.frames = []
        self.last_error = None
        labels = ["Greedy"] + [f"MCTS · {budget} simulations" for budget in self.config.budgets]
        self._make_cards(labels)
        self.subtitle.set(f"{self.config.size} × {self.config.size} {self.config.family} · "
                          f"seed {self.config.seed} · {self.config.n_rewards} known targets · "
                          f"{self.config.sim_price:g} energy / simulation")
        self.status.set("Preparing identical maps and starting observations...")
        self._jobs.put(("reset", self._generation, (self.config, self._session_factory)))
        self._update_play_button()

    def export_results(self, path=None):
        if self._closed or not self._initialized:
            return
        if path is None:
            path = self.export_path
        if path is None:
            path = filedialog.asksaveasfilename(parent=self.root, title="Export rover run",
                                              defaultextension=".json",
                                              filetypes=[("JSON run data", "*.json")])
        if not path:
            return
        self._jobs.put(("export", self._generation, str(path)))
        self.status.set(f"Exporting recorded run to {path}...")

    def _request_advance(self):
        if self._busy or not self._initialized or self._finished:
            return
        self._busy = True
        self.status.set("Computing autonomous decisions; search uses each rover's current belief...")
        self._jobs.put(("advance", self._generation, None))

    @staticmethod
    def _worker(jobs, messages, stop, current_generation):
        # Worker references contain no Tk objects, including the DemoApp itself.
        # That also keeps Tk variable destruction on the UI's owning thread.
        session = None
        session_generation = None
        while not stop.is_set():
            try:
                kind, generation, payload = jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if generation != current_generation[0] or stop.is_set():
                continue
            try:
                if kind == "reset":
                    config, session_factory = payload
                    session = session_factory(config)
                    session_generation = generation
                    frames = [_episode_frame(episode) for episode in session.episodes]
                    messages.put((generation, "reset", (frames, session.finished)))
                elif generation == session_generation and kind == "advance":
                    frames = []
                    for episode in session.episodes:
                        if stop.is_set() or generation != current_generation[0]:
                            break
                        if episode.finished:
                            frame = _episode_frame(episode)
                            frame["new_decision"] = False
                        else:
                            frame = deepcopy(episode.advance())
                            frame["new_decision"] = True
                        frames.append(frame)
                    if generation == current_generation[0]:
                        messages.put((generation, "advanced", (frames, session.finished)))
                elif generation == session_generation and kind == "export":
                    session.export(payload)
                    messages.put((generation, "exported", payload))
            except Exception as error:
                messages.put((generation, "error", f"{type(error).__name__}: {error}"))

    def _poll(self):
        if self._closed:
            return
        while True:
            try:
                generation, kind, payload = self._messages.get_nowait()
            except queue.Empty:
                break
            if generation != self._generation:
                continue
            if kind == "reset":
                self.frames, self._finished = payload
                self._planning = [None] * len(self.frames)
                self._initialized = True
                self._busy = False
                self._next_decision = time.monotonic() + 0.2
                self.status.set("Ready. Navigation is autonomous; Pause and Step control playback.")
                self.render_now()
            elif kind == "advanced":
                self._busy = False
                self._pending_frames, self._finished = payload
                self._animation_step = 0
                self._animation_total = max((len(_search_progress(frame))
                                             for frame in self._pending_frames), default=0)
                self._animation_next = 0.0
                if not self._animation_total:
                    self._finish_animation()
            elif kind == "exported":
                self.last_export = payload
                self.status.set(f"Exported run data: {payload}")
            elif kind == "error":
                self.last_error = payload
                self._busy = False
                self._running = False
                self._single_step = False
                self.status.set(f"Run stopped: {payload}")
            self._update_play_button()

        now = time.monotonic()
        if self._pending_frames is not None and (self._running or self._single_step):
            if now >= self._animation_next:
                self._animate_search(now)
        elif (self._running and self._initialized and not self._busy and not self._finished
              and now >= self._next_decision):
            self._request_advance()
        self._poll_after = self.root.after(25, self._poll)

    def _animate_search(self, now):
        if self._animation_step >= self._animation_total:
            self._finish_animation()
            return
        self._planning = []
        for frame in self._pending_frames:
            decision = frame.get("decision") or {}
            progress = _search_progress(frame)
            if progress:
                fraction = self._animation_step / max(1, self._animation_total - 1)
                index = min(len(progress) - 1, round(fraction * (len(progress) - 1)))
                self._planning.append({"snapshot": progress[index], "decision": decision})
            else:
                self._planning.append(None)
        self.render_now()
        self._animation_step += 1
        self._animation_next = now + max(0.025, 0.12 / max(0.1, self.speed.get()))
        self.status.set("Replaying actual MCTS search statistics; rovers stay in place while planning.")

    def _finish_animation(self):
        if self._pending_frames is None:
            return
        self.frames = self._pending_frames
        self._pending_frames = None
        self._planning = [None] * len(self.frames)
        self._single_step = False
        self._next_decision = time.monotonic() + 0.35 / max(0.1, self.speed.get())
        if self._finished:
            self._running = False
            scores = "  |  ".join(f"{frame['label']}: {frame['score']:g} points" for frame in self.frames)
            self.status.set(f"Comparison complete. {scores}")
        else:
            self.status.set("Actions executed and beliefs updated. Next decision uses the new observations.")
        self._update_play_button()
        self.render_now()

    def _update_play_button(self):
        self.play_button.configure(text="Pause" if self._running else "Start")
        self.play_button.configure(state="disabled" if self.finished else "normal")

    def render_now(self):
        if self._closed:
            return
        for index in range(len(self._cards)):
            self._draw_panel(index)
        self.root.update_idletasks()

    def _draw_panel(self, index):
        if self._closed or index >= len(self._cards):
            return
        canvas = self._cards[index]
        canvas.delete("all")
        if index >= len(self.frames):
            canvas.create_text(20, 20, text="Preparing autonomous mission...", anchor="nw",
                               fill=MUTED, font=("Segoe UI", 13))
            return
        frame = self.frames[index]
        planning = self._planning[index] if index < len(self._planning) else None
        width, height = max(320, canvas.winfo_width()), max(180, canvas.winfo_height())
        hud_scale = min(1.0, max(0.45, (height - 54) / 261))

        def sy(y):
            return 43 + (y - 43) * hud_scale

        def hud_font(size, family="Segoe UI", bold=False, minimum=8):
            parts = (family, max(minimum, round(size * hud_scale)))
            return parts + ("bold",) if bold else parts

        n = self.config.size
        side = min(height - 56, width * 0.55 - 12)
        cell_size = side / n
        x0, y0 = 14, 43
        tx = x0 + side + 18
        stat_width = width - tx - 16
        canvas.create_text(14, 12, text=frame["label"], anchor="nw", fill=TEXT,
                           font=("Segoe UI", 14, "bold"))
        terrain = {tuple(item["cell"]): item["kind"] for item in frame["terrain"]}
        targets = {tuple(cell) for cell in frame["discovered"]}
        collected = {tuple(cell) for cell in frame["collected"]}
        probabilities = frame["probabilities"]
        colors = {"free": FREE, "wall": WALL, "hazard": HAZARD}
        for row in range(n):
            for col in range(n):
                cell = (row, col)
                probability = probabilities[row][col]
                color = colors.get(terrain.get(cell), probability_color(probability)
                                   if self.heatmap.get() else HIDDEN)
                left, top = x0 + col * cell_size, y0 + row * cell_size
                canvas.create_rectangle(left, top, left + cell_size, top + cell_size,
                                        fill=color, outline="#314057", width=0.6)
                if cell not in terrain and self.heatmap.get() and probability > 0 and cell_size >= 19:
                    canvas.create_text(left + cell_size / 2, top + cell_size / 2,
                                       text=f"{probability:.0%}", fill="#bfd5ed",
                                       font=("Segoe UI", max(6, min(9, int(cell_size * 0.25)))))
                if cell in targets:
                    cx, cy = left + cell_size / 2, top + cell_size / 2
                    if cell in collected:
                        radius = cell_size * 0.16
                        canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius,
                                           outline="#26845a", width=2)
                    else:
                        canvas.create_polygon(*self._star(cx, cy, cell_size * 0.35),
                                              fill="#16854e", outline="#0c6238", width=1)

        decision = planning["decision"] if planning else (frame.get("decision") or {})
        if self.ghosts.get():
            for path in decision.get("rollout_paths", [])[:3]:
                points = [coordinate for row, col in path
                          for coordinate in (x0 + (col + 0.5) * cell_size,
                                             y0 + (row + 0.5) * cell_size)]
                if len(points) >= 4:
                    canvas.create_line(*points, fill=PLANNING, width=1.2, dash=(3, 4))
        path = frame.get("path", [])
        if len(path) >= 2:
            points = [coordinate for row, col in path
                      for coordinate in (x0 + (col + 0.5) * cell_size,
                                         y0 + (row + 0.5) * cell_size)]
            canvas.create_line(*points, fill="#5595d5", width=2)
        if frame.get("pos") is not None:
            row, col = frame["pos"]
            cx, cy = x0 + (col + 0.5) * cell_size, y0 + (row + 0.5) * cell_size
            radius = cell_size * 0.29
            canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius,
                               fill=ROVER, outline="#f0fbff", width=2)
            canvas.create_oval(cx - radius / 3, cy - radius / 3, cx + radius / 3, cy + radius / 3,
                               fill="#166375", outline="")

        simulations = int(planning["snapshot"].get("simulations", 0)) if planning else 0
        planning_extra = simulations * self.config.sim_price
        battery = max(0.0, frame["time_left"] - planning_extra)
        movement = frame["movement_energy"]
        planning_energy = frame["planning_energy"] + planning_extra
        total = frame.get("initial_battery", battery + movement + planning_energy)
        total = max(float(total), 1e-9)
        canvas.create_text(tx, sy(47), text=f"{frame['score']:g}", anchor="nw", fill=TEXT,
                           font=hud_font(24, bold=True, minimum=16))
        canvas.create_text(tx + 64, sy(59), text="mission points", anchor="nw", fill=MUTED,
                           font=hud_font(10))
        canvas.create_text(tx, sy(90),
                           text=f"Targets  {len(collected)} / {self.config.n_rewards} collected",
                           anchor="nw", fill=TARGET, font=hud_font(11, bold=True))
        canvas.create_text(tx, sy(111), text=f"{len(targets)} discovered  ·  Step {frame['step']}",
                           anchor="nw", fill=MUTED, font=hud_font(10))
        canvas.create_text(tx, sy(141), text=f"Battery  {battery:.2f} / {total:g}", anchor="nw",
                           fill=TEXT, font=hud_font(11, bold=True))
        left = tx
        for amount, color in ((movement, MOVEMENT), (planning_energy, PLANNING), (battery, REMAINING)):
            right = min(tx + stat_width, left + stat_width * amount / total)
            canvas.create_rectangle(left, sy(166), right, sy(175), fill=color, outline="")
            left = right
        canvas.create_text(tx, sy(183), text=f"Driving {movement:.2f}    Planning {planning_energy:.2f}",
                           anchor="nw", fill=MUTED, font=hud_font(9))

        if planning:
            stats = planning["snapshot"].get("action_stats", {})
            title = f"Search replay  {simulations} / {decision.get('simulations', 0)}"
        else:
            stats = decision.get("action_stats", {})
            if decision.get("simulations", 0):
                title = f"Last search  {decision['simulations']} simulations"
            elif "greedy" in frame["label"].lower():
                title = "Greedy policy · no planning charge"
            elif frame["done"]:
                title = "Mission ended · no further search"
            elif decision:
                title = "No search · movement reserve"
            else:
                title = "MCTS awaiting first search"
        canvas.create_text(tx, sy(214), text=title, anchor="nw", fill=PLANNING if stats else MUTED,
                           font=hud_font(10, bold=True))
        row_y = sy(238)
        for action, values in stats.items():
            visits = values.get("visits", 0)
            value = values.get("value", 0.0)
            canvas.create_text(tx, row_y, text=f"{action}  {visits:>3} visits  future {value:>6.2f}",
                               anchor="nw", fill=TEXT, font=hud_font(9, family="Consolas"))
            row_y += 18 * hud_scale
        if not stats:
            action = decision.get("action")
            canvas.create_text(tx, row_y, text=f"Last action: {action or '—'}", anchor="nw",
                               fill=TEXT, font=hud_font(10))
        if frame["done"] and not planning:
            reason = str(frame.get("end_reason") or "complete").replace("_", " ")
            canvas.create_text(width - 14, 15, text=f"Finished · {reason}",
                               anchor="ne", fill=TARGET, font=("Segoe UI", 9, "bold"))

    @staticmethod
    def _star(cx, cy, radius):
        points = []
        for index in range(10):
            angle = -math.pi / 2 + index * math.pi / 5
            distance = radius if index % 2 == 0 else radius * 0.43
            points.extend((cx + math.cos(angle) * distance, cy + math.sin(angle) * distance))
        return points

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._generation += 1
        self._worker_generation[0] = self._generation
        self._stop.set()
        self.root.after_cancel(self._poll_after)
        self.root.destroy()


def launch_demo(config, export_path=None):
    """Open the autonomous demo and block until its window is closed."""
    root = tk.Tk()
    DemoApp(root, config, export_path=export_path)
    root.mainloop()
