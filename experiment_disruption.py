"""
experiment_disruption.py
==========================
The actual headline result of this project. Every prior comparison ran
under stationary conditions, where we already showed (Section V of the
report) that a hand-coded rule is nearly unbeatable. This experiment tests
the one thing a frozen static rule structurally cannot do: notice and
adapt to a network disruption it was never told about.

SCENARIO: edge_1 loses 3 of its 4 cores (a partial hardware failure or
resource contention event) from t=8000ms to t=13000ms, then recovers.

Compared:
  - Type-Aware Static     : the strongest static baseline. Keeps sending
                             half of all microservices to edge_1 regardless
                             of its condition, since it has no notion of
                             live state at all.
  - Greedy-Shortest-Queue : reacts to queue length only, no task-type logic.
  - Q-Learning (frozen)   : the Phase 2 agent, trained once, deployed with
                             no further learning. Tests whether a policy
                             learned under normal conditions generalizes to
                             a state (a badly backed-up edge_1) it rarely
                             saw during training.
  - Q-Learning (online)   : the SAME trained agent, but with learning left
                             on (small epsilon) during the disruption. This
                             is the "warm-started" idea from the proposed
                             disruption-gated architecture: does letting it
                             keep learning during the anomaly help it adapt
                             faster than the frozen version?
  - Oracle                : upper bound; always sees the true node state.
"""

import random
import copy
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from config import DEFAULT_SIM_CONFIG, TaskType
from simulator import NetworkSimulator
from schedulers import GreedyShortestQueueScheduler, TypeAwareStaticScheduler
from oracle_scheduler import OracleScheduler
from q_learning_scheduler import QLearningScheduler
from dqn_scheduler import DQNScheduler
from train_q_learning import load_q_table, train as train_q_learning, save_q_table
from train_dqn import load_dqn_net, train as train_dqn, save_dqn_net

DISRUPTION = [("edge_1", 8000.0, 13000.0, 1)]  # edge_1: 4 cores -> 1 core, for 5s
BIN_MS = 250.0


def bin_latency_over_time(tasks, sim_time_ms, bin_ms=BIN_MS, task_type=TaskType.MICROSERVICE):
    """Mean latency of `task_type` tasks, bucketed into bin_ms windows by
    finish time. Microservices are the right lens here: AI tasks always
    target the cloud regardless of edge_1's condition, so they're not
    directly affected by this disruption."""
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


def run_scenario(scheduler, seed=42):
    cfg = DEFAULT_SIM_CONFIG
    sim = NetworkSimulator(scheduler=scheduler, cfg=cfg, seed=seed, disruptions=DISRUPTION)
    tasks = sim.run()
    return tasks


def recovery_metrics(bin_centers, means, disruption_start=8000, disruption_end=13000, recover_window=2000):
    pre = means[(bin_centers < disruption_start)]
    during = means[(bin_centers >= disruption_start) & (bin_centers < disruption_end)]
    post = means[(bin_centers >= disruption_end) & (bin_centers < disruption_end + recover_window)]
    pre_mean = np.nanmean(pre) if len(pre) else float("nan")
    peak = np.nanmax(during) if len(during) else float("nan")
    post_mean = np.nanmean(post) if len(post) else float("nan")
    return pre_mean, peak, post_mean


def main():
    print("Loading trained agents (Tabular Q-Learning + DQN)...")
    try:
        q_table = load_q_table()
        print("  loaded trained_q_table.pkl")
    except FileNotFoundError:
        print("  no saved Q-table, training fresh...")
        q_table, _, _ = train_q_learning()
        save_q_table(q_table)

    try:
        dqn_net = load_dqn_net()
        print("  loaded trained_dqn_net.pkl")
    except FileNotFoundError:
        print("  no saved DQN network, training fresh...")
        scheduler, _, _ = train_dqn()
        dqn_net = scheduler.net
        save_dqn_net(dqn_net)

    cfg = DEFAULT_SIM_CONFIG

    scenarios = {
        "Type-Aware Static": lambda: TypeAwareStaticScheduler(),
        "Greedy-Shortest-Queue": lambda: GreedyShortestQueueScheduler(),
        "Q-Learning (Tabular, frozen)": lambda: QLearningScheduler(cfg, training=False, q_table=q_table, rng=random.Random(0)),
        "DQN (frozen)": lambda: DQNScheduler(cfg, training=False, net=dqn_net, rng=random.Random(0)),
        "DQN (online, warm-started)": lambda: DQNScheduler(
            cfg, training=True, epsilon=0.05, net=copy.deepcopy(dqn_net), rng=random.Random(1)),
        "Oracle (Myopic Upper Bound)": lambda: OracleScheduler(cfg),
    }

    results = {}
    print("\nRunning disruption scenario for each scheduler...")
    for name, factory in scenarios.items():
        tasks = run_scenario(factory(), seed=42)
        bin_centers, means = bin_latency_over_time(tasks, cfg.sim_time_ms)
        results[name] = (bin_centers, means)
        pre, peak, post = recovery_metrics(bin_centers, means)
        print(f"  {name:36s} pre={pre:6.1f}ms  peak-during-disruption={peak:6.1f}ms  "
              f"post-recovery(+2s)={post:6.1f}ms")

    plot(results)


def plot(results, outpath="disruption_recovery.png"):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(13, 6))

    palette = {
        "Type-Aware Static": "#C0504D",
        "Greedy-Shortest-Queue": "#B8860B",
        "Q-Learning (Tabular, frozen)": "#4472C4",
        "DQN (frozen)": "#3E8E57",
        "DQN (online, warm-started)": "#E377C2",
        "Oracle (Myopic Upper Bound)": "#6B4C9A",
    }

    for name, (x, y) in results.items():
        ax.plot(x, y, label=name, color=palette.get(name), linewidth=1.8)

    ax.axvspan(8000, 13000, color="red", alpha=0.08, label="Disruption window (edge_1: 4\u21921 cores)")
    ax.set_xlabel("Simulated time (ms)")
    ax.set_ylabel("Mean microservice latency (ms), 250ms bins")
    ax.set_title("Recovery Speed After a Mid-Run Capacity Failure")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved -> {outpath}")


if __name__ == "__main__":
    main()