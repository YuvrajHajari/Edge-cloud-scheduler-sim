"""
main.py
=======
Phase 1 driver: runs every baseline scheduler under IDENTICAL workload
conditions (same seed -> same task arrival sequence) so comparisons are
fair, then prints a summary table and saves comparison plots.

This is also the "is the environment even sane?" check before we build
anything RL-related on top of it: if Greedy-Shortest-Queue doesn't clearly
beat Random, or if latency doesn't visibly rise as load increases, the
simulator has a bug -- fix that before writing a single line of Gymnasium
or Q-learning code.
"""

import copy
import matplotlib.pyplot as plt
import seaborn as sns

from config import DEFAULT_SIM_CONFIG
from schedulers import (RoundRobinScheduler, RandomScheduler,
                         GreedyShortestQueueScheduler, TypeAwareStaticScheduler)
from oracle_scheduler import OracleScheduler
from simulator import NetworkSimulator
from metrics import summarize, print_summary_table
import random


def run_all_baselines(seed: int = 42):
    """Run every baseline scheduler with the same seed/config and return
    (summaries, per_scheduler_tasks) for downstream plotting."""
    cfg = DEFAULT_SIM_CONFIG
    scheduler_factories = {
        "Round-Robin": lambda: RoundRobinScheduler(),
        "Random": lambda: RandomScheduler(random.Random(seed)),
        "Greedy-Shortest-Queue": lambda: GreedyShortestQueueScheduler(),
        "Type-Aware Static": lambda: TypeAwareStaticScheduler(),
        "Oracle (Myopic Upper Bound)": lambda: OracleScheduler(cfg),
    }

    summaries = []
    all_tasks = {}
    for name, factory in scheduler_factories.items():
        sim = NetworkSimulator(scheduler=factory(), cfg=cfg, seed=seed)
        tasks = sim.run()
        summary = summarize(name, tasks, cfg.sim_time_ms)
        summaries.append(summary)
        all_tasks[name] = tasks

    return summaries, all_tasks


def plot_comparison(summaries, outpath="baseline_comparison.png"):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    names = [s.scheduler_name for s in summaries]
    latency = [s.mean_latency_ms for s in summaries]
    energy = [s.mean_energy_mj for s in summaries]
    miss = [s.deadline_miss_rate * 100 for s in summaries]

    sns.barplot(x=names, y=latency, ax=axes[0], hue=names, legend=False, palette="Blues_d")
    axes[0].set_title("Mean End-to-End Latency")
    axes[0].set_ylabel("ms")

    sns.barplot(x=names, y=energy, ax=axes[1], hue=names, legend=False, palette="Oranges_d")
    axes[1].set_title("Mean Energy per Task")
    axes[1].set_ylabel("mJ")

    sns.barplot(x=names, y=miss, ax=axes[2], hue=names, legend=False, palette="Reds_d")
    axes[2].set_title("Deadline Miss Rate")
    axes[2].set_ylabel("%")

    for ax in axes:
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Static Baseline Scheduler Comparison (Phase 1)", fontsize=14)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved comparison plot -> {outpath}")


if __name__ == "__main__":
    summaries, all_tasks = run_all_baselines(seed=42)
    print_summary_table(summaries)
    plot_comparison(summaries)