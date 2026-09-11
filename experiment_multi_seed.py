"""
experiment_multi_seed.py
==========================
Every result so far comes from a single random seed (42). That's fine for
debugging, but not for a defensible claim -- a reviewer can reasonably ask
"is Type-Aware Static actually better, or did you get lucky with that
seed?" This experiment reruns every scheduler across multiple seeds and
reports mean +/- standard deviation, plus a boxplot showing the spread.
"""

import random
import statistics as stats
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from config import DEFAULT_SIM_CONFIG
from schedulers import (RoundRobinScheduler, RandomScheduler,
                         GreedyShortestQueueScheduler, TypeAwareStaticScheduler)
from oracle_scheduler import OracleScheduler
from simulator import NetworkSimulator
from metrics import summarize

SEEDS = list(range(1, 11))  # 10 independent runs per scheduler


def scheduler_factories(cfg, seed):
    return {
        "Round-Robin": lambda: RoundRobinScheduler(),
        "Random": lambda: RandomScheduler(random.Random(seed)),
        "Greedy-Shortest-Queue": lambda: GreedyShortestQueueScheduler(),
        "Type-Aware Static": lambda: TypeAwareStaticScheduler(),
        "Oracle (Myopic Upper Bound)": lambda: OracleScheduler(cfg),
    }


def run_multi_seed():
    """Returns a long-format list of dicts, one row per (scheduler, seed)."""
    cfg = DEFAULT_SIM_CONFIG
    rows = []
    for seed in SEEDS:
        for name, factory in scheduler_factories(cfg, seed).items():
            sim = NetworkSimulator(scheduler=factory(), cfg=cfg, seed=seed)
            tasks = sim.run()
            summary = summarize(name, tasks, cfg.sim_time_ms)
            rows.append({
                "scheduler": name,
                "seed": seed,
                "mean_latency_ms": summary.mean_latency_ms,
                "mean_energy_mj": summary.mean_energy_mj,
                "deadline_miss_rate": summary.deadline_miss_rate,
            })
        print(f"  seed {seed} done")
    return pd.DataFrame(rows)


def print_stats_table(df):
    print("\nMean latency (ms), aggregated over 10 seeds:")
    print(f"{'Scheduler':30s} {'mean':>8s} {'std':>8s} {'min':>8s} {'max':>8s}")
    for name, group in df.groupby("scheduler"):
        vals = group["mean_latency_ms"]
        print(f"{name:30s} {vals.mean():8.2f} {vals.std():8.2f} {vals.min():8.2f} {vals.max():8.2f}")


def plot_boxplot(df, outpath="multi_seed_robustness.png"):
    sns.set_theme(style="whitegrid")
    order = ["Random", "Round-Robin", "Greedy-Shortest-Queue",
             "Type-Aware Static", "Oracle (Myopic Upper Bound)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(data=df, x="scheduler", y="mean_latency_ms", order=order, ax=axes[0], hue="scheduler", legend=False, palette="Blues_d")
    axes[0].set_title("Latency Spread Across 10 Seeds")
    axes[0].set_ylabel("Mean latency (ms)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)

    sns.boxplot(data=df, x="scheduler", y="deadline_miss_rate", order=order, ax=axes[1], hue="scheduler", legend=False, palette="Reds_d")
    axes[1].set_title("Deadline Miss Rate Spread Across 10 Seeds")
    axes[1].set_ylabel("Deadline miss rate")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=25)

    fig.suptitle("Statistical Robustness: 10 Independent Seeds per Scheduler", fontsize=14)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved multi-seed robustness plot -> {outpath}")


if __name__ == "__main__":
    print(f"Running {len(SEEDS)} seeds x 5 schedulers = {len(SEEDS)*5} simulations...")
    df = run_multi_seed()
    print_stats_table(df)
    plot_boxplot(df)