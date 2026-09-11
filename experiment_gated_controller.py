"""
experiment_gated_controller.py
================================
Runs the real GatedController through the same mid-run capacity failure
used in experiment_disruption.py, and checks two things: whether it
actually detects the disruption and switches in time, and whether the
resulting behaviour is competitive with (or better than) running either
sub-policy alone for the whole simulation.
"""

import random
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from config import DEFAULT_SIM_CONFIG, TaskType
from simulator import NetworkSimulator
from schedulers import TypeAwareStaticScheduler
from oracle_scheduler import OracleScheduler
from q_learning_scheduler import QLearningScheduler
from gated_controller import GatedController
from train_q_learning import load_q_table, train as train_q_learning, save_q_table

DISRUPTION = [("edge_1", 8000.0, 13000.0, 1), ("edge_2", 8000.0, 13000.0, 1)]
BIN_MS = 250.0


def bin_latency_over_time(tasks, sim_time_ms, bin_ms=BIN_MS, task_type=TaskType.MICROSERVICE):
    n_bins = int(sim_time_ms // bin_ms) + 1
    sums = np.zeros(n_bins)
    counts = np.zeros(n_bins)
    for t in tasks:
        if t.task_type != task_type or t.finish_time_ms is None:
            continue
        b = int(t.finish_time_ms // bin_ms)
        if b < n_bins:
            sums[b] += t.total_latency_ms
            counts[b] += 1
    means = np.divide(sums, counts, out=np.full(n_bins, np.nan), where=counts > 0)
    bin_centers = (np.arange(n_bins) + 0.5) * bin_ms
    return bin_centers, means


def main():
    print("Loading trained Tabular Q-Learning agent...")
    try:
        q_table = load_q_table()
        print("  loaded trained_q_table.pkl")
    except FileNotFoundError:
        print("  no saved Q-table, training fresh...")
        q_table, _, _ = train_q_learning()
        save_q_table(q_table)

    cfg = DEFAULT_SIM_CONFIG

    def make_gated():
        static = TypeAwareStaticScheduler()
        rl = QLearningScheduler(cfg, training=False, q_table=q_table, rng=random.Random(0))
        return GatedController(static, rl)

    scenarios = {
        "Type-Aware Static (always)": lambda: TypeAwareStaticScheduler(),
        "Q-Learning (always, frozen)": lambda: QLearningScheduler(cfg, training=False, q_table=q_table, rng=random.Random(0)),
        "Gated Controller (auto-switch)": make_gated,
        "Oracle (Myopic Upper Bound)": lambda: OracleScheduler(cfg),
    }

    results = {}
    gated_scheduler_ref = None
    print("\nRunning disruption scenario for each scheduler...")
    for name, factory in scenarios.items():
        scheduler = factory()
        sim = NetworkSimulator(scheduler=scheduler, cfg=cfg, seed=42, disruptions=DISRUPTION)
        tasks = sim.run()
        bin_centers, means = bin_latency_over_time(tasks, cfg.sim_time_ms)
        results[name] = (bin_centers, means)
        if isinstance(scheduler, GatedController):
            gated_scheduler_ref = scheduler
        pre = np.nanmean(means[bin_centers < 8000])
        peak = np.nanmax(means[(bin_centers >= 8000) & (bin_centers < 13000)])
        post = np.nanmean(means[(bin_centers >= 13000) & (bin_centers < 15000)])
        print(f"  {name:32s} pre={pre:6.1f}ms  peak-during-disruption={peak:6.1f}ms  post-recovery(+2s)={post:6.1f}ms")

    print("\nGated controller mode transitions:")
    for t, transition in gated_scheduler_ref.transition_log:
        print(f"  t={t:8.1f}ms  {transition}")

    plot(results, gated_scheduler_ref)


def plot(results, gated_scheduler, outpath="gated_controller_recovery.png"):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(13, 6))

    palette = {
        "Type-Aware Static (always)": "#C0504D",
        "Q-Learning (always, frozen)": "#4472C4",
        "Gated Controller (auto-switch)": "#3E8E57",
        "Oracle (Myopic Upper Bound)": "#6B4C9A",
    }

    for name, (x, y) in results.items():
        lw = 2.4 if "Gated" in name else 1.6
        ax.plot(x, y, label=name, color=palette.get(name), linewidth=lw)

    ax.axvspan(8000, 13000, color="red", alpha=0.08, label="Disruption window (both edges: 4\u21921 cores)")

    for t, transition in gated_scheduler.transition_log:
        ax.axvline(t, color="black", linestyle=":", alpha=0.6, linewidth=1.0)
        ax.annotate(transition, xy=(t, ax.get_ylim()[1]*0.9), fontsize=7.5, rotation=90,
                    ha="right", va="top", color="black")

    ax.set_xlabel("Simulated time (ms)")
    ax.set_ylabel("Mean microservice latency (ms), 250ms bins")
    ax.set_title("Auto-Switching Gated Controller vs. Always-On Policies")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved -> {outpath}")


if __name__ == "__main__":
    main()