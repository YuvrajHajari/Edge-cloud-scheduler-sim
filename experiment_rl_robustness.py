"""
experiment_rl_robustness.py
==============================
Every static baseline and the Oracle were validated across multiple seeds
and multiple traffic levels (experiment_multi_seed.py, experiment_load_sweep.py)
before being trusted. Neither RL agent (Tabular Q-Learning, DQN) had been
put through that same bar -- their "good result" so far rests on a single
seed at a single traffic level, a weaker standard of proof than everything
else in this project. This experiment closes that gap.

Both agents are trained ONCE (at the baseline load, seed 42) and then
FROZEN. Testing the frozen policy across seeds/loads it never specifically
trained on is an honest generalization test, not a retrain-and-hope
exercise: it asks "does what this agent learned actually hold up," the
same question experiment_disruption.py asked, but for ordinary variation
rather than a hard failure.
"""

import random
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from config import DEFAULT_SIM_CONFIG, scaled_config
from simulator import NetworkSimulator
from metrics import summarize
from schedulers import TypeAwareStaticScheduler
from oracle_scheduler import OracleScheduler
from q_learning_scheduler import QLearningScheduler
from dqn_scheduler import DQNScheduler
from train_q_learning import load_q_table, train as train_q_learning, save_q_table
from train_dqn import load_dqn_net, train as train_dqn, save_dqn_net

SEEDS = list(range(1, 11))
LOAD_MULTIPLIERS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def get_trained_agents():
    """Load previously trained agents from disk; train fresh only if no
    saved checkpoint exists, so repeated experiments don't retrain
    needlessly (DQN training is the expensive part)."""
    try:
        q_table = load_q_table()
        print("Loaded existing trained_q_table.pkl")
    except FileNotFoundError:
        print("No saved Q-table found, training fresh...")
        q_table, _, _ = train_q_learning()
        save_q_table(q_table)

    try:
        dqn_net = load_dqn_net()
        print("Loaded existing trained_dqn_net.pkl")
    except FileNotFoundError:
        print("No saved DQN network found, training fresh...")
        scheduler, _, _ = train_dqn()
        dqn_net = scheduler.net
        save_dqn_net(dqn_net)

    return q_table, dqn_net


def scheduler_factories(cfg, q_table, dqn_net, seed):
    return {
        "Type-Aware Static": lambda: TypeAwareStaticScheduler(),
        "Q-Learning (Tabular)": lambda: QLearningScheduler(cfg, training=False, q_table=q_table, rng=random.Random(0)),
        "DQN": lambda: DQNScheduler(cfg, training=False, net=dqn_net, rng=random.Random(0)),
        "Oracle (Myopic Upper Bound)": lambda: OracleScheduler(cfg),
    }


def run_multi_seed(q_table, dqn_net):
    cfg = DEFAULT_SIM_CONFIG
    rows = []
    for seed in SEEDS:
        for name, factory in scheduler_factories(cfg, q_table, dqn_net, seed).items():
            sim = NetworkSimulator(scheduler=factory(), cfg=cfg, seed=seed)
            tasks = sim.run()
            s = summarize(name, tasks, cfg.sim_time_ms)
            rows.append({"scheduler": name, "seed": seed,
                         "mean_latency_ms": s.mean_latency_ms,
                         "deadline_miss_rate": s.deadline_miss_rate})
        print(f"  seed {seed} done")
    return pd.DataFrame(rows)


def run_load_sweep(q_table, dqn_net):
    results = {name: {} for name in scheduler_factories(DEFAULT_SIM_CONFIG, q_table, dqn_net, 42)}
    for mult in LOAD_MULTIPLIERS:
        cfg = scaled_config(DEFAULT_SIM_CONFIG, mult)
        for name, factory in scheduler_factories(cfg, q_table, dqn_net, 42).items():
            sim = NetworkSimulator(scheduler=factory(), cfg=cfg, seed=42)
            tasks = sim.run()
            results[name][mult] = summarize(name, tasks, cfg.sim_time_ms)
        print(f"  load x{mult} done")
    return results


def plot_multi_seed(df, outpath="rl_multi_seed_robustness.png"):
    sns.set_theme(style="whitegrid")
    order = ["Type-Aware Static", "Q-Learning (Tabular)", "DQN", "Oracle (Myopic Upper Bound)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.boxplot(data=df, x="scheduler", y="mean_latency_ms", order=order, ax=axes[0],
                hue="scheduler", legend=False, palette="Blues_d")
    axes[0].set_title("Latency Spread Across 10 Seeds")
    axes[0].set_ylabel("Mean latency (ms)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)

    sns.boxplot(data=df, x="scheduler", y="deadline_miss_rate", order=order, ax=axes[1],
                hue="scheduler", legend=False, palette="Reds_d")
    axes[1].set_title("Deadline Miss Rate Spread Across 10 Seeds")
    axes[1].set_ylabel("Deadline miss rate")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle("RL Agent Robustness: 10 Unseen Traffic Seeds (frozen policies)", fontsize=13)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"Saved -> {outpath}")


def plot_load_sweep(results, outpath="rl_load_sweep.png"):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    palette = {"Type-Aware Static": "#3E8E57", "Q-Learning (Tabular)": "#4472C4",
               "DQN": "#6B4C9A", "Oracle (Myopic Upper Bound)": "#C0504D"}

    for name, per_load in results.items():
        xs = sorted(per_load.keys())
        latency = [per_load[x].mean_latency_ms for x in xs]
        miss = [per_load[x].deadline_miss_rate * 100 for x in xs]
        axes[0].plot(xs, latency, marker="o", label=name, color=palette.get(name))
        axes[1].plot(xs, miss, marker="o", label=name, color=palette.get(name))

    axes[0].set_title("Mean Latency vs. Traffic Load")
    axes[0].set_xlabel("Load multiplier (x baseline arrival rate, trained only at 1.0x)")
    axes[0].set_ylabel("Mean latency (ms)")

    axes[1].set_title("Deadline Miss Rate vs. Traffic Load")
    axes[1].set_xlabel("Load multiplier (x baseline arrival rate, trained only at 1.0x)")
    axes[1].set_ylabel("Deadline miss rate (%)")
    axes[1].legend(loc="upper left", fontsize=8)

    fig.suptitle("RL Agent Generalization to Untrained Traffic Levels", fontsize=13)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"Saved -> {outpath}")


if __name__ == "__main__":
    q_table, dqn_net = get_trained_agents()

    print("\nRunning 10-seed robustness check...")
    df = run_multi_seed(q_table, dqn_net)
    print("\nMean latency (ms) by scheduler, across 10 seeds:")
    print(df.groupby("scheduler")["mean_latency_ms"].agg(["mean", "std", "min", "max"]))
    plot_multi_seed(df)

    print("\nRunning load sweep (0.5x-2.0x, agents trained only at 1.0x)...")
    results = run_load_sweep(q_table, dqn_net)
    plot_load_sweep(results)