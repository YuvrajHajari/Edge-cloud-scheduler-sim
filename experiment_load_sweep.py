"""
experiment_load_sweep.py
=========================
Runs every scheduler across a sweep of traffic intensities (0.5x - 2.0x the
baseline arrival rate) instead of a single fixed load point. This is
standard systems-evaluation rigor: a scheduler that looks great at one
arrival rate can fall apart (or, just as informatively, all schedulers can
converge in performance) as load changes -- a single-point comparison
can't tell you which. It also directly shows *where* static heuristics
start to break down, which is exactly the operating region an RL agent
needs to handle well.
"""

import random
import matplotlib.pyplot as plt
import seaborn as sns

from config import DEFAULT_SIM_CONFIG, scaled_config
from schedulers import (RoundRobinScheduler, RandomScheduler,
                         GreedyShortestQueueScheduler, TypeAwareStaticScheduler)
from oracle_scheduler import OracleScheduler
from simulator import NetworkSimulator
from metrics import summarize

LOAD_MULTIPLIERS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
SEED = 42


def scheduler_factories(cfg, seed):
    return {
        "Round-Robin": lambda: RoundRobinScheduler(),
        "Random": lambda: RandomScheduler(random.Random(seed)),
        "Greedy-Shortest-Queue": lambda: GreedyShortestQueueScheduler(),
        "Type-Aware Static": lambda: TypeAwareStaticScheduler(),
        "Oracle (Myopic Upper Bound)": lambda: OracleScheduler(cfg),
    }


def run_sweep():
    """Returns a dict: {scheduler_name: {multiplier: RunSummary}}."""
    results = {name: {} for name in scheduler_factories(DEFAULT_SIM_CONFIG, SEED)}

    for mult in LOAD_MULTIPLIERS:
        cfg = scaled_config(DEFAULT_SIM_CONFIG, mult)
        for name, factory in scheduler_factories(cfg, SEED).items():
            sim = NetworkSimulator(scheduler=factory(), cfg=cfg, seed=SEED)
            tasks = sim.run()
            results[name][mult] = summarize(name, tasks, cfg.sim_time_ms)
        print(f"  load x{mult} done")

    return results


def plot_sweep(results, outpath="load_sweep.png"):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    palette = sns.color_palette("colorblind", n_colors=len(results))

    for (name, per_load), color in zip(results.items(), palette):
        xs = sorted(per_load.keys())
        latency = [per_load[x].mean_latency_ms for x in xs]
        miss = [per_load[x].deadline_miss_rate * 100 for x in xs]
        axes[0].plot(xs, latency, marker="o", label=name, color=color)
        axes[1].plot(xs, miss, marker="o", label=name, color=color)

    axes[0].set_title("Mean Latency vs. Traffic Load")
    axes[0].set_xlabel("Load multiplier (x baseline arrival rate)")
    axes[0].set_ylabel("Mean latency (ms)")

    axes[1].set_title("Deadline Miss Rate vs. Traffic Load")
    axes[1].set_xlabel("Load multiplier (x baseline arrival rate)")
    axes[1].set_ylabel("Deadline miss rate (%)")

    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Scheduler Robustness Across Traffic Intensity", fontsize=14)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved load-sweep plot -> {outpath}")


if __name__ == "__main__":
    print("Running load sweep (this runs 5 schedulers x 6 load levels = 30 simulations)...")
    results = run_sweep()
    plot_sweep(results)

    print("\nSummary (mean latency ms @ each load multiplier):")
    header = "Scheduler".ljust(30) + "".join(f"x{m:<8}" for m in LOAD_MULTIPLIERS)
    print(header)
    for name, per_load in results.items():
        row = name.ljust(30) + "".join(f"{per_load[m].mean_latency_ms:<9.1f}" for m in LOAD_MULTIPLIERS)
        print(row)