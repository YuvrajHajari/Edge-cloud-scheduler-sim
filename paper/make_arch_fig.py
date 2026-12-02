"""Draws the system-architecture figure (paper Fig. 1).

    python paper/make_arch_fig.py   ->  paper/figures/fig_architecture.png

Node parameters are read from config.NODE_SPECS so the figure cannot drift
from the simulator.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from config import NODE_SPECS  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.set_xlim(0, 144)
ax.set_ylim(0, 77)
ax.axis("off")
FS = 6.0


def box(x, y, w, h, text, fc="#ffffff", ec="#333333", fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(x0, y0, x1, y1, color="#333333", ls="-", rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, ls=ls, shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"))


def label(x, y, text, color="#333333", ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=5.6, color=color, linespacing=1.25)


# --- workload (left, top)
box(2, 48, 24, 18, "Device workload\nmicroservices (p = 0)\nAI tasks (p = 1)\nPoisson or MMPP-2", fc="#f2f2f2")

# --- dispatcher (centre, top)
box(36, 34, 40, 35, "", fc="#eaf1fb", ec="#2e75b6")
ax.text(56, 65.5, "Dispatcher (one decision per arrival)", ha="center", va="center", fontsize=FS,
        fontweight="bold", color="#1f4e79")
box(39, 52, 34, 9, "Priority-aware replay predictor\nexact start time on each node", fs=5.8)
box(39, 37.5, 34, 10, "Policy: Reservation-EFT, ES rule,\nor baseline; argmin over\noffload targets", fs=5.8)
arrow(56, 52, 56, 47.5)
arrow(26, 57, 36, 57)
label(31, 59.5, "task")

# --- nodes (right)
NX, NW, NH = 104, 38, 13


def node_box(y, name, s):
    box(NX, y, NW, NH, f"{name}: {s.cores} cores, {s.freq_ghz:g} GHz\n{s.bandwidth_mbps:g} Mbps uplink, "
                       f"{s.prop_delay_ms:g} ms\nnon-preemptive priority queue",
        fc="#fdf3e7", ec="#c55a11", fs=5.8)


node_box(54, "edge_1", NODE_SPECS["edge_1"])
node_box(35, "edge_2", NODE_SPECS["edge_2"])
node_box(13, "cloud", NODE_SPECS["cloud"])
for y in (60.5, 41.5, 19.5):
    arrow(76, 42.5, NX, y, color="#555555")
label(86, 53.5, "upload ($T^{tx}$)", color="#555555")

# --- committed state feedback (dashed, below the upload arrows)
arrow(NX, 65, 73, 58, color="#2e75b6", ls="--", rad=0.15)
label(90, 73, "node state read at decision time: running end times\nand per-class pending lists (committed at dispatch)",
      color="#1f4e79")

# --- metrics (centre, bottom)
box(36, 2, 40, 24, "Metrics and objective\nper-class miss rate, p99 latency,\nenergy, realized cost;\n"
                   "unfinished tasks charged the miss\npenalty plus censored latency",
    fc="#eef7ee", ec="#548235")
arrow(NX, 16, 76, 12, color="#548235")
label(90, 9.5, "completion", color="#548235")

# --- offline ES training (left, bottom)
box(2, 6, 24, 30, "Offline ES training\nantithetic pairs,\nrank shaping, Adam;\nrandomized training\nscenarios only",
    fc="#f7f0fa", ec="#7030a0")
arrow(36, 14, 26, 14, color="#7030a0")
label(31, 17.5, "episode\nobjective", color="#7030a0")
arrow(14, 36, 39, 41, color="#7030a0", rad=-0.35)
label(18, 44, "weights $\\theta$", color="#7030a0")

out = os.path.join(HERE, "figures")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig_architecture.png"), dpi=300, bbox_inches="tight")
print("wrote", os.path.join(out, "fig_architecture.png"))
