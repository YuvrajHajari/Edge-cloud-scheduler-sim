"""
train_dqn.py
=============
Trains the DQN agent, tracks convergence, freezes it, and evaluates it
against every prior scheduler: the static baselines, the Oracle, AND the
Phase 2 Tabular Q-Learning agent. The three-way RL comparison (Tabular vs.
DQN vs. Oracle) is the actual Phase 3 deliverable, not just "DQN exists."
"""

import random
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import DEFAULT_SIM_CONFIG
from simulator import NetworkSimulator
from metrics import summarize, print_summary_table
from dqn_scheduler import DQNScheduler
from schedulers import (RoundRobinScheduler, RandomScheduler,
                         GreedyShortestQueueScheduler, TypeAwareStaticScheduler)
from oracle_scheduler import OracleScheduler
from train_q_learning import train as train_q_learning, save_q_table

N_TRAIN_EPISODES = 200
EPSILON_START = 0.35
EPSILON_END = 0.02
SEED = 42
DQN_NET_PATH = "trained_dqn_net.pkl"


def save_dqn_net(net, path=DQN_NET_PATH):
    """Persist the trained Q-network so other scripts can reuse it
    without retraining (DQN training is far more expensive than tabular)."""
    with open(path, "wb") as f:
        pickle.dump(net, f)
    print(f"Saved trained DQN network -> {path}")


def load_dqn_net(path=DQN_NET_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def train():
    cfg = DEFAULT_SIM_CONFIG
    scheduler = DQNScheduler(cfg, epsilon=EPSILON_START, training=True,
                              rng=random.Random(SEED), np_rng=np.random.default_rng(SEED))
    episode_cost, episode_miss = [], []

    for ep in range(N_TRAIN_EPISODES):
        scheduler.epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * (ep / max(1, N_TRAIN_EPISODES - 1))
        scheduler._pending = None  # don't link transitions across episode boundaries
        sim = NetworkSimulator(scheduler=scheduler, cfg=cfg, seed=SEED + ep)
        tasks = sim.run()
        summary = summarize(f"ep{ep}", tasks, cfg.sim_time_ms)
        episode_cost.append(summary.mean_cost)
        episode_miss.append(summary.deadline_miss_rate)

        if ep % 20 == 0 or ep == N_TRAIN_EPISODES - 1:
            print(f"  episode {ep:3d}  epsilon={scheduler.epsilon:.3f}  "
                  f"mean_cost={summary.mean_cost:.3f}  miss_rate={summary.deadline_miss_rate:.2%}")

    print(f"\nTraining complete. Replay buffer holds {len(scheduler.buffer)} transitions.")
    return scheduler, episode_cost, episode_miss


def plot_convergence(episode_cost, episode_miss, outpath="dqn_convergence.png"):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    episodes = list(range(len(episode_cost)))

    axes[0].plot(episodes, episode_cost, color="#6B4C9A", linewidth=1.5)
    axes[0].set_title("Mean Joint Cost per Training Episode (DQN)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Mean cost (lower is better)")

    axes[1].plot(episodes, [m * 100 for m in episode_miss], color="#C0504D", linewidth=1.5)
    axes[1].set_title("Deadline Miss Rate per Training Episode (DQN)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Deadline miss rate (%)")

    fig.suptitle("DQN Training Convergence", fontsize=14)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"Saved -> {outpath}")


def evaluate_all(dqn_scheduler, q_table, seed=42):
    cfg = DEFAULT_SIM_CONFIG
    frozen_dqn = dqn_scheduler.freeze()

    from q_learning_scheduler import QLearningScheduler
    frozen_tabular = QLearningScheduler(cfg, training=False, q_table=q_table, rng=random.Random(0))

    scheduler_factories = {
        "Round-Robin": lambda: RoundRobinScheduler(),
        "Random": lambda: RandomScheduler(random.Random(seed)),
        "Greedy-Shortest-Queue": lambda: GreedyShortestQueueScheduler(),
        "Type-Aware Static": lambda: TypeAwareStaticScheduler(),
        "Q-Learning (Tabular, Phase 2)": lambda: frozen_tabular,
        "DQN (Phase 3)": lambda: frozen_dqn,
        "Oracle (Myopic Upper Bound)": lambda: OracleScheduler(cfg),
    }

    summaries = []
    for name, factory in scheduler_factories.items():
        sim = NetworkSimulator(scheduler=factory(), cfg=cfg, seed=seed)
        tasks = sim.run()
        summaries.append(summarize(name, tasks, cfg.sim_time_ms))
    return summaries


if __name__ == "__main__":
    print("Training Tabular Q-Learning (Phase 2, for comparison)...")
    q_table, _, _ = train_q_learning()
    save_q_table(q_table)

    print(f"\nTraining DQN for {N_TRAIN_EPISODES} episodes...")
    dqn_scheduler, episode_cost, episode_miss = train()
    plot_convergence(episode_cost, episode_miss)
    save_dqn_net(dqn_scheduler.net)

    print("\nEvaluating all schedulers (stationary conditions, seed=42)...")
    summaries = evaluate_all(dqn_scheduler, q_table, seed=42)
    print_summary_table(summaries)