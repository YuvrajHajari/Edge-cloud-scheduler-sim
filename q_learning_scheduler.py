"""
q_learning_scheduler.py
========================
Phase 2: the first actual reinforcement-learning agent in this project.
Implements the MDP formalized in MDP_SPEC.md as a Tabular Q-Learning
policy, plugged into the exact same BaseScheduler interface every static
baseline and the Oracle already use, so comparisons are apples-to-apples
through the same simulator and metrics code.

STATE (discretized, per MDP_SPEC.md section 2):
    (task_type, queue_bin(edge_1), queue_bin(edge_2), queue_bin(cloud))
    Queue lengths are bucketed into 4 bins {0, 1-2, 3-5, 6+} to keep the
    Q-table small and fast to learn (4^3 * 2 = 128 discrete states).

ACTION: choose one of OFFLOAD_TARGETS (edge_1, edge_2, cloud).

REWARD: a design decision worth being explicit about. A task's TRUE cost
is only known once it finishes processing, which can happen well after
several other tasks have already arrived and been routed. Waiting for
that true cost to attach it to the right (state, action) pair requires
either delayed/asynchronous credit assignment or a synchronous
single-task-at-a-time simulation (losing the realistic concurrency this
project is built around).

Instead, this agent uses the SAME predicted-cost formula the Oracle uses
(oracle_scheduler.py): given the node's current per-core free times, it
computes the predicted latency and energy for the specific action taken,
and uses NEGATIVE predicted cost as an immediate reward. This keeps the
reward available at decision time, ties it directly to the (state, action)
pair the standard Q-learning update requires, and, as a side benefit,
means the agent is being evaluated against literally the same yardstick
the Oracle is, making the eventual agent-vs-oracle comparison exact rather
than approximate.

UPDATE: standard tabular Q-learning,
    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
applied one step in arrears: the update for a decision fires as soon as
the NEXT task arrives and its state is observed, treating consecutive
task arrivals as consecutive MDP steps (per MDP_SPEC.md section 6).
"""

import random
from collections import defaultdict

import numpy as np

from config import OFFLOAD_TARGETS, TaskType, SimConfig
from schedulers import BaseScheduler
from sla_floor import SLAFloor


def _queue_bin(q: int) -> int:
    if q == 0:
        return 0
    elif q <= 2:
        return 1
    elif q <= 5:
        return 2
    return 3


class QLearningScheduler(BaseScheduler):
    name = "Q-Learning (RL)"

    def __init__(self, cfg: SimConfig, alpha: float = 0.15, gamma: float = 0.95,
                 epsilon: float = 0.2, training: bool = True, q_table: dict = None,
                 rng: random.Random = None, use_sla_floor: bool = False):
        self.cfg = cfg
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.training = training
        self.rng = rng if rng is not None else random.Random(0)
        self.q = q_table if q_table is not None else defaultdict(lambda: np.zeros(len(OFFLOAD_TARGETS)))
        self._pending = None
        self.sla_floor = SLAFloor() if use_sla_floor else None

    def _state(self, task, nodes):
        type_idx = 0 if task.task_type == TaskType.MICROSERVICE else 1
        bins = tuple(_queue_bin(nodes[n].queue_length) for n in OFFLOAD_TARGETS)
        return (type_idx,) + bins

    def _predicted_reward(self, task, nodes, action_idx):
        name = OFFLOAD_TARGETS[action_idx]
        node = nodes[name]
        spec = node.effective_spec()
        now = task.arrival_time_ms

        tx_delay = task.transmission_delay_ms(spec)
        predicted_arrival = now + tx_delay
        earliest_core_free = min(node.core_free_times)
        predicted_start = max(predicted_arrival, earliest_core_free)
        proc_delay = task.processing_delay_ms(spec)

        predicted_latency = (predicted_start - now) + proc_delay
        predicted_energy = (task.processing_energy_mj(spec)
                             + task.transmission_energy_mj(spec, tx_delay))

        predicted_cost = (task.gamma_t * (predicted_latency / self.cfg.latency_norm_ms)
                           + task.gamma_e * (predicted_energy / self.cfg.energy_norm_mj))
        reward = -predicted_cost

        if self.sla_floor is not None:
            predicted_deadline_met = predicted_latency <= task.deadline_ms
            reward = self.sla_floor.adjusted_reward(reward, predicted_deadline_met)
            self.sla_floor.record(predicted_deadline_met)

        return reward

    def choose_node(self, task, nodes: dict) -> str:
        state = self._state(task, nodes)

        if self.training and self.rng.random() < self.epsilon:
            action = self.rng.randrange(len(OFFLOAD_TARGETS))
        else:
            action = int(np.argmax(self.q[state]))

        reward = self._predicted_reward(task, nodes, action)

        if self.training and self._pending is not None:
            prev_state, prev_action, prev_reward = self._pending
            best_next = np.max(self.q[state])
            td_target = prev_reward + self.gamma * best_next
            self.q[prev_state][prev_action] += self.alpha * (td_target - self.q[prev_state][prev_action])

        self._pending = (state, action, reward)
        return OFFLOAD_TARGETS[action]

    def freeze(self):
        """Return a frozen, evaluation-only copy: no exploration, no
        further learning."""
        return QLearningScheduler(self.cfg, training=False, q_table=self.q, rng=self.rng)