"""
train_q_learning_curriculum.py
================================
The disruption experiments so far used an agent trained ONLY on ordinary
traffic. It never saw a genuinely degraded node during training, only
occasional, self-clearing queue spikes that happen under normal load. That
turned out to matter: experiment_gated_controller.py showed the controller
correctly switching control to this agent during a harsh, both-edges-down
disruption, and the agent still underperforming the plain static rule,
because it was improvising rather than applying anything it had actually
learned about failures.

This script trains a second agent on a curriculum: most episodes are
ordinary traffic, exactly like before, but a fraction of episodes inject a
randomized disruption, sometimes one edge server losing most of its
capacity, sometimes both, at a random point in the episode. The agent
therefore gets real experience with exactly the kind of state the gated
controller will hand it control during, instead of only ever generalizing
to it from unrelated normal-load observations.

The two resulting Q-tables (normal-only vs. curriculum) are saved
separately so they can be compared directly rather than one overwriting
the other.
"""

import random
from config import DEFAULT_SIM_CONFIG
from simulator import NetworkSimulator
from metrics import summarize
from q_learning_scheduler import QLearningScheduler
from train_q_learning import save_q_table

N_TRAIN_EPISODES = 200
EPSILON_START = 0.35
EPSILON_END = 0.02
SEED = 42
DISRUPTION_EPISODE_FRACTION = 0.4  # 40% of training episodes include a disruption
CURRICULUM_Q_TABLE_PATH = "trained_q_table_curriculum.pkl"


def sample_disruption(rng: random.Random, sim_time_ms: float):
    """Randomize which node(s) fail, when, and for how long, so the agent
    does not just memorize one fixed failure pattern."""
    pattern = rng.choice(["single", "single", "dual"])  # dual less frequent, matching real-world rarity
    start = rng.uniform(sim_time_ms * 0.25, sim_time_ms * 0.65)
    duration = rng.uniform(2000.0, 6000.0)
    end = min(start + duration, sim_time_ms - 500.0)
    reduced = rng.choice([1, 2])

    if pattern == "single":
        node = rng.choice(["edge_1", "edge_2"])
        return [(node, start, end, reduced)]
    else:
        return [("edge_1", start, end, reduced), ("edge_2", start, end, reduced)]


def train():
    cfg = DEFAULT_SIM_CONFIG
    rng = random.Random(SEED)
    disruption_rng = random.Random(SEED + 999)
    q_table = None
    episode_cost, episode_miss = [], []

    for ep in range(N_TRAIN_EPISODES):
        epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * (ep / max(1, N_TRAIN_EPISODES - 1))
        scheduler = QLearningScheduler(cfg, epsilon=epsilon, training=True, q_table=q_table, rng=rng)

        disruptions = None
        if disruption_rng.random() < DISRUPTION_EPISODE_FRACTION:
            disruptions = sample_disruption(disruption_rng, cfg.sim_time_ms)

        sim = NetworkSimulator(scheduler=scheduler, cfg=cfg, seed=SEED + ep, disruptions=disruptions)
        tasks = sim.run()
        summary = summarize(f"ep{ep}", tasks, cfg.sim_time_ms)
        episode_cost.append(summary.mean_cost)
        episode_miss.append(summary.deadline_miss_rate)
        q_table = scheduler.q

        if ep % 20 == 0 or ep == N_TRAIN_EPISODES - 1:
            tag = "DISRUPTED" if disruptions else "normal"
            print(f"  episode {ep:3d} [{tag:9s}] epsilon={epsilon:.3f}  "
                  f"mean_cost={summary.mean_cost:.3f}  miss_rate={summary.deadline_miss_rate:.2%}")

    print(f"\nCurriculum training complete. Q-table has {len(q_table)} visited states.")
    return q_table, episode_cost, episode_miss


if __name__ == "__main__":
    print(f"Training Tabular Q-Learning with a disruption curriculum "
          f"({DISRUPTION_EPISODE_FRACTION:.0%} of episodes include a failure)...")
    q_table, episode_cost, episode_miss = train()
    save_q_table(q_table, path=CURRICULUM_Q_TABLE_PATH)