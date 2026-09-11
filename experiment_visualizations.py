"""
experiment_visualizations.py
==============================
Deeper diagnostic visualizations for a single representative run:

1. Node utilization over time  -- shows load-balancing behavior visually
   instead of only as a single averaged number.
2. Node queue length over time -- shows congestion building/clearing.
3. A Gantt-style task execution timeline for a short window -- the most
   intuitive artifact for a live viva: you can literally point at a
   colored bar and say "this is an AI task occupying edge_1's only core
   for 400ms, which is why the microservice behind it had to wait."

These all run on the Type-Aware Static scheduler by default (the strongest
non-oracle baseline) since it's the most informative "what does good
behavior actually look like" reference; swap SCHEDULER_TO_VISUALIZE to
inspect any other policy's behavior the same way.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from config import DEFAULT_SIM_CONFIG, OFFLOAD_TARGETS
from schedulers import TypeAwareStaticScheduler
from simulator import NetworkSimulator
from task import TaskType

SCHEDULER_TO_VISUALIZE = "Type-Aware Static"
GANTT_WINDOW_MS = (0, 400)  # zoom into the first 400ms for readability


def run_with_monitoring():
    cfg = DEFAULT_SIM_CONFIG
    sim = NetworkSimulator(scheduler=TypeAwareStaticScheduler(), cfg=cfg,
                            seed=42, monitor_interval_ms=25.0)
    tasks = sim.run()
    return sim, tasks


def plot_timeseries(sim, outpath="timeseries.png"):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for name in OFFLOAD_TARGETS:
        series = [pt for pt in sim.timeseries if pt["node"] == name]
        times = [pt["time_ms"] for pt in series]
        util = [pt["utilization"] for pt in series]
        qlen = [pt["queue_len"] for pt in series]
        axes[0].plot(times, util, label=name)
        axes[1].plot(times, qlen, label=name)

    axes[0].set_title(f"Node Utilization Over Time ({SCHEDULER_TO_VISUALIZE})")
    axes[0].set_ylabel("Utilization (fraction of cores busy)")
    axes[0].legend(loc="upper right")

    axes[1].set_title(f"Node Queue Length Over Time ({SCHEDULER_TO_VISUALIZE})")
    axes[1].set_ylabel("Tasks waiting")
    axes[1].set_xlabel("Simulated time (ms)")
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"Saved -> {outpath}")


def plot_gantt(tasks, outpath="gantt.png"):
    sns.set_theme(style="whitegrid")
    window_start, window_end = GANTT_WINDOW_MS

    # Only tasks whose processing interval overlaps the window
    visible = []
    for t in tasks:
        if t.finish_time_ms is None:
            continue
        proc_start = t.finish_time_ms - t.proc_delay_ms
        proc_end = t.finish_time_ms
        if proc_end >= window_start and proc_start <= window_end:
            visible.append((t, proc_start, proc_end))

    fig, ax = plt.subplots(figsize=(12, 4))
    node_order = OFFLOAD_TARGETS
    colors = {TaskType.MICROSERVICE: "#4C72B0", TaskType.AI_TASK: "#C44E52"}

    for row_idx, node_name in enumerate(node_order):
        bars = [(max(start, window_start), min(end, window_end) - max(start, window_start))
                for (t, start, end) in visible if t.assigned_node == node_name]
        colors_for_bars = [colors[t.task_type] for (t, start, end) in visible if t.assigned_node == node_name]
        for (xstart, width), c in zip(bars, colors_for_bars):
            ax.broken_barh([(xstart, max(width, 1.0))], (row_idx - 0.4, 0.8), facecolors=c, edgecolors="black", linewidth=0.3)

    ax.set_yticks(range(len(node_order)))
    ax.set_yticklabels(node_order)
    ax.set_xlim(window_start, window_end)
    ax.set_xlabel("Simulated time (ms)")
    ax.set_title(f"Task Execution Timeline, {window_start}-{window_end}ms window ({SCHEDULER_TO_VISUALIZE})")

    legend_handles = [mpatches.Patch(color=colors[TaskType.MICROSERVICE], label="Microservice"),
                       mpatches.Patch(color=colors[TaskType.AI_TASK], label="AI Task")]
    ax.legend(handles=legend_handles, loc="upper right")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"Saved -> {outpath}")


if __name__ == "__main__":
    sim, tasks = run_with_monitoring()
    plot_timeseries(sim)
    plot_gantt(tasks)