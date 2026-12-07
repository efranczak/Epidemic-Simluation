import copy
import random
import tkinter as tk

import numpy as np
import matplotlib.animation as animation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from models import SpatialSEIR, EMPTY, DEAD
from plot import plot_heatmap

# nazwa: (domyślna, min, max, krok)
PARAMS = dict(
    S=(9990, 1000, 100000, 10),
    I=(10, 0, 5000, 1),
    R=(0, 0, 100000, 10),
    E=(0, 0, 5000, 1),
    infectionFactor=(0.5, 0, 3, 0.01),
    infectionPeroid=(7, 1, 30, 0.5),
    incubationPeroid=(5, 1, 30, 0.5),
    immunityPeroid=(180, 1, 1000, 1),
    lethality=(0.1, 0, 1, 0.01),
    naturalLethality=(1 / (70 * 365), 0, 1e-3, 1e-6),
    p_far=(0.01, 0, 0.3, 0.005),
    fear=(0.0, 0, 1, 0.01)
)

LABELS = dict(
    S="Podatni (S)",
    I="Zakażeni (I)",
    R="Ozdrowieni / odporni (R)",
    E="Zarażeni, nie zarażający innych (E)",
    infectionFactor="Zaraźliwość kontaktu z sąsiadem (β)",
    infectionPeroid="Okres zakaźności [dni] (γ)",
    incubationPeroid="Okres inkubacji [dni] (σ)",
    immunityPeroid="Czas odporności [dni] (ω)",
    lethality="Śmiertelność choroby (α)",
    naturalLethality="Śmiertelność naturalna [1/dzień] (μ)",
    p_far="Ułamek osób z dalekim kontaktem (p)",
    fear="Redukcja podatności po kontakcie z zakażonym / strach (a)",
)

PLOT_LABELS = {
    "S" : "Podatni (S)",
    "I" : "Zakażeni (I)",
    "R" : "Ozdrowieni / odporni (R)",
    "E" : "Zarażeni, nie zarażający innych (E)"
}

INT_PARAMS = {"S", "I", "R", "E"}

BG = "#242424"
PANEL = "#2b2b2b"
FG = "#e0e0e0"
ACCENT = "#5ab0ff"

# gdzie który stan ląduje na siatce 2x2
GRID = {"S": (0, 0), "E": (0, 1), "I": (1, 0), "R": (1, 1)}


def state_layer(field, index):
    """Warstwa do heatmapy: pusto / zmarli / inny stan / dany stan."""
    out = np.zeros(field.shape)
    out[field != EMPTY] = 0.28
    out[field == DEAD] = 0.06
    out[field == index] = 1.0
    return out


def fmt(name, v):
    if name in INT_PARAMS:
        return str(int(round(v)))
    if PARAMS[name][2] < 0.01:
        return f"{v:.2e}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def clean(name, v):
    if name in INT_PARAMS:
        return int(round(v))
    step = PARAMS[name][3]
    return round(v / step) * step


class Window(tk.Tk):
    def __init__(self, dt=0.1, steps_per_frame=5, interval=30):
        self.dirty = False

        super().__init__()
        self.dt = dt
        self.steps_per_frame = steps_per_frame
        self.interval = interval

        self.map_seed = random.randrange(2**31)
        self.running = False
        self.resizing = False
        self.rebuild_job = None
        self.resize_job = None
        self.resizing_job = None

        self.configure(bg=BG)
        self.title("SEIRS epidemic simulation")
        self.geometry("1150x780")
        self.init_window()

    # ---------- UI ----------
    def init_window(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        panel = tk.Frame(self, bg=PANEL, width=320)
        panel.grid(row=0, column=0, sticky="ns", padx=(12, 6), pady=12)
        panel.grid_propagate(False)

        tk.Label(panel, text="Parametry modelu", bg=PANEL, fg=FG,
                 font=("TkDefaultFont", 11, "bold")).pack(pady=(10, 4))

        self.sliders = {}
        self.value_labels = {}
        for name, (val, lo, hi, step) in PARAMS.items():
            row = tk.Frame(panel, bg=PANEL)
            row.pack(fill="x", padx=10, pady=(6, 0))
            tk.Label(row, text=LABELS[name], bg=PANEL, fg=FG,
                     anchor="w").pack(side="left")
            value_label = tk.Label(row, text=fmt(name, val), bg=PANEL,
                                   fg=ACCENT, anchor="e")
            value_label.pack(side="right")

            slider = tk.Scale(panel, from_=lo, to=hi, resolution=step,
                              orient="horizontal", showvalue=False,
                              bg=PANEL, fg=FG, troughcolor=BG,
                              highlightthickness=0, bd=0, sliderrelief="flat",
                              activebackground=ACCENT)
            slider.set(val)
            slider.pack(fill="x", padx=10, pady=(0, 2))

            self.sliders[name] = slider
            self.value_labels[name] = value_label

        btns = tk.Frame(panel, bg=PANEL)
        btns.pack(fill="x", padx=10, pady=(14, 4))

        self.buttonRun = tk.Button(btns, text="Start", command=self.toggle,
                                   bg="#1f6aa5", fg="white", relief="flat",
                                   activebackground="#2a80c5", bd=0, pady=6)
        self.buttonRun.pack(side="left", expand=True, fill="x", padx=(0, 4))

        for text, cmd, pad in (("Reset", self.reset, (4, 4)),
                               ("Nowa mapa", self.new_map, (4, 0))):
            tk.Button(btns, text=text, command=cmd, bg=PANEL, fg=FG,
                      relief="solid", bd=1, activebackground="#3a3a3a",
                      pady=6).pack(side="left", expand=True, fill="x", padx=pad)

        plot_frame = tk.Frame(self, bg=BG)
        plot_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=12)

        self.fig = Figure(figsize=(8, 7), facecolor=BG, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg=BG, highlightthickness=0)
        widget.pack(fill="both", expand=True, padx=6, pady=6)

        # resize z opóźnieniem, zamiast przerysowania przy każdym evencie
        widget.unbind("<Configure>")
        widget.bind("<Configure>", self.on_canvas_configure)
        self.bind("<Configure>", self.on_window_configure)

        self.ani = animation.FuncAnimation(
            self.fig, self.animate, interval=self.interval,
            blit=True, cache_frame_data=False)

        self.build()
        for name, slider in self.sliders.items():
            slider.configure(command=lambda _, n=name: self.on_param_change(n))

    def on_canvas_configure(self, event):
        if self.resize_job:
            self.after_cancel(self.resize_job)
        self.resize_job = self.after(100, lambda: self.canvas.resize(event))

    def on_window_configure(self, event):
        if event.widget is not self:
            return
        # na czas przeciągania okna wstrzymaj animację
        self.resizing = True
        if self.resizing_job:
            self.after_cancel(self.resizing_job)
        self.resizing_job = self.after(150, self.stop_resizing)

    def stop_resizing(self):
        self.resizing = False

    # ---------- model ----------
    def read_params(self):
        return {name: clean(name, s.get()) for name, s in self.sliders.items()}

    def build(self, restore=False):
        if restore:
            self.model = copy.deepcopy(self.initial_model)
        else:
            self.dirty = False
            self.model = SpatialSEIR(**self.read_params(), seed=self.map_seed)
            self.initial_model = copy.deepcopy(self.model)

        self.state_index = {
            "S": self.model.S_VAL,
            "E": self.model.E_VAL,
            "I": self.model.I_VAL,
            "R": self.model.R_VAL,
        }
        field = self.model.get_field()

        self.fig.clear()
        axes = self.fig.subplots(2, 2)

        self.images = {}
        for name, index in self.state_index.items():
            ax = axes[GRID[name]]
            self.images[name] = plot_heatmap(
                state_layer(field, index), ax=ax,
                cmap="inferno", vmin=0, vmax=1, title=PLOT_LABELS[name])
            self.style_axis(ax)

        self.fig.set_layout_engine("constrained")
        self.title_text = self.fig.suptitle(self.model.info(), color=FG)
        self.canvas.draw()
        self.fig.set_layout_engine("none")

    def style_axis(self, ax):
            ax.set_facecolor(BG)
            ax.title.set_color(FG)
            ax.tick_params(colors=FG)
            ax.xaxis.label.set_color(FG)
            ax.yaxis.label.set_color(FG)
            for spine in ax.spines.values():
                spine.set_color("#555555")

    def animate(self, _):
        if not self.running or self.resizing:
            return []

        for _ in range(self.steps_per_frame):
            self.model.step(self.dt)

        field = self.model.get_field()
        for name, index in self.state_index.items():
            self.images[name].set_data(state_layer(field, index))
        self.title_text.set_text(self.model.info())
        return list(self.images.values())

    # ---------- przyciski ----------
    def toggle(self):
        if not self.running and self.dirty:
            self.build()
        self.running = not self.running
        self.buttonRun.configure(text="Pauza" if self.running else "Start")

    def reset(self):
        self.running = False
        self.buttonRun.configure(text="Start")
        self.build(restore=not self.dirty)

    def new_map(self):
        self.map_seed = random.randrange(2 ** 31)
        self.running = False
        self.buttonRun.configure(text="Start")
        self.build()

    def on_param_change(self, name):
        value = clean(name, self.sliders[name].get())
        self.value_labels[name].configure(text=fmt(name, value))
        self.dirty = True