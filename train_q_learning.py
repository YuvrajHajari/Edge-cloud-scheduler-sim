"""
train_q_learning.py
=====================
Trains the Tabular Q-Learning agent across many episodes (each episode =
one full NetworkSimulator run), tracking convergence, then freezes the
learned policy and evaluates it head-to-head against every existing
baseline using the exact same simulator and metrics code.

This is the first result in the project where "RL" is not aspirational.
"""

import random
import pickle
import copy
import matplotlib.pyplot as plt
import seaborn as sns

from config import DEFAULT_SIM_CONFIG
from simulator import NetworkSimulator
from metrics import summarize, print_summary_table
from q_learning_scheduler import QLearningScheduler
from schedulers import (RoundRobinScheduler, RandomScheduler,
                         GreedyShortestQueueScheduler, TypeAwareStaticScheduler)
from oracle_scheduler import OracleScheduler

N_TRAIN_EPISODES = 200
EPSILON_START = 0.35
EPSILON_END = 0.02
SEED = 42
Q_TABLE_PATH = "trained_q_table.pkl"


def save_q_table(q_table, path=Q_TABLE_PATH):
    """Persist the trained Q-table so other scripts (robustness checks,
    the disruption experiment) can reuse it without retraining from
    scratch every time."""
    with open(path, "wb") as f:
        pickle.dump(dict(q_table), f)  # defaultdict's lambda isn't picklable; plain dict is
    print(f"Saved trained Q-table -> {path}")


def load_q_table(path=Q_TABLE_PATH):
    """Load a previously saved Q-table, re-wrapped as a defaultdict so
    states never visited during training still return zeros instead of
    raising KeyError (important when evaluating under conditions, e.g. a
    different load level, the agent never trained under)."""
    import numpy as np
    from collections import defaultdict
    with open(path, "rb") as f:
        raw = pickle.load(f)
    q_table = defaultdict(lambda: np.zeros(3))
    q_table.update(raw)
    return q_table


def train():
    cfg = DEFAULT_SIM_CONFIG
    rng = random.Random(SEED)
    q_table = None
    episode_mean_cost = []
    episode_miss_rate = []

    for ep in range(N_TRAIN_EPISODES):
        epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * (ep / max(1, N_TRAIN_EPISODES - 1))
        scheduler = QLearningScheduler(cfg, epsilon=epsilon, training=True,
                                        q_table=q_table, rng=rng)
        # Vary the seed per episode so the agent sees diverse traffic,
        # while the Q-table itself persists and accumulates across episodes.
        sim = NetworkSimulator(scheduler=scheduler, cfg=cfg, seed=SEED + ep)
        tasks = sim.run()
        summary = summarize(f"ep{ep}", tasks, cfg.sim_time_ms)
        episode_mean_cost.append(summary.mean_cost)
        episode_miss_rate.append(summary.deadline_miss_rate)
        q_table = scheduler.q  # carry the learned table into the next episode

        if ep % 10 == 0 or ep == N_TRAIN_EPISODES - 1:
            print(f"  episode {ep:3d}  epsilon={epsilon:.3f}  "
                  f"mean_cost={summary.mean_cost:.3f}  miss_rate={summary.deadline_miss_rate:.2%}")

    print(f"\nTraining complete. Q-table has {len(q_table)} visited states "
          f"(out of 128 possible discretized states).")
    return q_table, episode_mean_cost, episode_miss_rate


def plot_convergence(episode_mean_cost, episode_miss_rate, outpath="q_learning_convergence.png"):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    episodes = list(range(len(episode_mean_cost)))

    axes[0].plot(episodes, episode_mean_cost, color="#1F4E79", linewidth=1.5)
    axes[0].set_title("Mean Joint Cost per Training Episode")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Mean cost (lower is better)")

    axes[1].plot(episodes, [m * 100 for m in episode_miss_rate], color="#C0504D", linewidth=1.5)
    axes[1].set_title("Deadline Miss Rate per Training Episode")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Deadline miss rate (%)")

    fig.suptitle("Q-Learning Training Convergence", fontsize=14)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"Saved -> {outpath}")


def evaluate(q_table, seed: int = 42):
    cfg = DEFAULT_SIM_CONFIG
    frozen = QLearningScheduler(cfg, training=False, q_table=q_table, rng=random.Random(0))

    scheduler_factories = {
        "Round-Robin": lambda: RoundRobinScheduler(),
        "Random": lambda: RandomScheduler(random.Random(seed)),
        "Greedy-Shortest-Queue": lambda: GreedyShortestQueueScheduler(),
        "Type-Aware Static": lambda: TypeAwareStaticScheduler(),
        "Q-Learning (RL, trained)": lambda: frozen,
        "Oracle (Myopic Upper Bound)": lambda: OracleScheduler(cfg),
    }

    summaries = []
    for name, factory in scheduler_factories.items():
        sim = NetworkSimulator(scheduler=factory(), cfg=cfg, seed=seed)
        tasks = sim.run()
        summaries.append(summarize(name, tasks, cfg.sim_time_ms))
    return summaries


if __name__ == "__main__":
    print(f"Training Tabular Q-Learning for {N_TRAIN_EPISODES} episodes...")
    q_table, episode_cost, episode_miss = train()
    plot_convergence(episode_cost, episode_miss)
    save_q_table(q_table)

    print("\nEvaluating frozen trained policy against all baselines "
          "(stationary conditions, seed=42)...")
    summaries = evaluate(q_table, seed=42)
    print_summary_table(summaries)