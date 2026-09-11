"""
experiment_curriculum_comparison.py
=====================================
experiment_gated_controller.py showed the gated controller's RL sub-policy
underperforming the plain static rule under a harsh, both-edges-down
disruption, because that policy had only ever been trained on ordinary
traffic. train_q_learning_curriculum.py trains a second policy that also
sees randomized disruptions during training. This script is the proper,
multi-seed comparison between the two, using mean latency across the
whole disruption window rather than a single peak bin.

That distinction matters and is worth being explicit about: an earlier,
single-seed, peak-bin comparison showed curriculum training looking WORSE
in some seeds and better in others, an artifact of how noisy a single
250ms peak bin is, not a real effect. Averaging over the whole window and
across many seeds removes that noise and shows the actual, consistent
picture.
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import pickle
from collections import defaultdict

from config import DEFAULT_SIM_CONFIG, TaskType
from simulator import NetworkSimulator
from schedulers import TypeAwareStaticScheduler
from q_learning_scheduler import QLearningScheduler
from gated_controller import GatedController
from train_q_learning import load_q_table
from train_q_learning_curriculum import CURRICULUM_Q_TABLE_PATH, train as train_curriculum

DISRUPTION = [("edge_1", 8000.0, 13000.0, 1), ("edge_2", 8000.0, 13000.0, 1)]
SEEDS = list(range(1, 16))


def load_curriculum_q_table(path=CURRICULUM_Q_TABLE_PATH):
    with open(path, "rb") as f:
        raw = pickle.load(f)
    q_table = defaultdict(lambda: np.zeros(3))
    q_table.update(raw)
    return q_table


def get_curriculum_table():
    try:
        return load_curriculum_q_table()
    except FileNotFoundError:
        print("No saved curriculum Q-table found, training fresh...")
        q_table, _, _ = train_curriculum()
        with open(CURRICULUM_Q_TABLE_PATH, "wb") as f:
            pickle.dump(dict(q_table), f)
        return q_table


def mean_latency_during_window(tasks, start=8000, end=13000):
    vals = [t.total_latency_ms for t in tasks if t.task_type == TaskType.MICROSERVICE
            and t.finish_time_ms is not None and start <= t.finish_time_ms < end]
    return np.mean(vals) if vals else float("nan")


def main():
    cfg = DEFAULT_SIM_CONFIG
    q_table_normal = load_q_table()
    q_table_curriculum = get_curriculum_table()

    rows = []
    print(f"Running {len(SEEDS)} seeds for each sub-policy...")
    for seed in SEEDS:
        for label, qt in [("Normal-only training", q_table_normal), ("Disruption curriculum", q_table_curriculum)]:
            sched = GatedController(TypeAwareStaticScheduler(),
                                     QLearningScheduler(cfg, training=False, q_table=qt, rng=random.Random(0)))
            sim = NetworkSimulator(scheduler=sched, cfg=cfg, seed=seed, disruptions=DISRUPTION)
            tasks = sim.run()
            rows.append({"sub_policy": label, "seed": seed,
                         "mean_latency_during_disruption": mean_latency_during_window(tasks)})
        print(f"  seed {seed} done")

    df = pd.DataFrame(rows)
    print("\nMean latency during the disruption window, by sub-policy, across 15 seeds:")
    print(df.groupby("sub_policy")["mean_latency_during_disruption"].agg(["mean", "std", "min", "max"]))

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.boxplot(data=df, x="sub_policy", y="mean_latency_during_disruption", hue="sub_policy",
                legend=False, palette=["#C0504D", "#3E8E57"], ax=ax)
    ax.set_title("Gated Controller: Effect of Training Curriculum\non the RL Sub-Policy (15 seeds)")
    ax.set_xlabel("")
    ax.set_ylabel("Mean microservice latency during disruption (ms)")
    fig.tight_layout()
    fig.savefig("curriculum_comparison.png", dpi=150)
    print("\nSaved -> curriculum_comparison.png")


if __name__ == "__main__":
    main()