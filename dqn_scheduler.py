"""
dqn_scheduler.py
=================
Phase 3: scales the RL agent from a Q-table to a small neural network.

WHY this is a genuine upgrade, not just "the same thing with a bigger
hammer": the Tabular Q-Learning agent (Phase 2) could only use a
DISCRETIZED state (queue length bucketed into 4 bins per node) because a
table needs a finite number of rows. Cramming in more detail, like live
node UTILIZATION as a continuous 0-1 value, would explode the table size
combinatorially. A neural network has no such restriction: it takes
continuous inputs directly. This agent's state is therefore genuinely
richer than the tabular agent's: task type, raw (normalized) queue length
per node, AND live utilization per node, all as continuous features.

STATE (8-dimensional, continuous):
    [is_microservice, is_ai_task,
     queue_edge1, queue_edge2, queue_cloud   (normalized),
     util_edge1, util_edge2, util_cloud]      (already 0-1)

ACTION / REWARD: identical to the Tabular agent (same OFFLOAD_TARGETS
action space, same predicted-cost-based reward), so the two are a fair,
apples-to-apples architectural comparison, not a comparison muddied by
also changing the objective.

ALGORITHM: standard DQN -- an online network picks actions and is trained
by gradient descent on sampled minibatches from a replay buffer; a
separate, periodically-synced target network stabilizes the learning
target, exactly as in the original DQN literature (and as used, in
heavier variants, across Papers 1, 3, 4, and 5 of the literature review).
"""

import random

import numpy as np

from config import OFFLOAD_TARGETS, TaskType, SimConfig
from schedulers import BaseScheduler
from mlp import SimpleMLP
from sla_floor import SLAFloor

STATE_DIM = 8
ACTION_DIM = len(OFFLOAD_TARGETS)
QUEUE_NORM = 10.0  # rough scale to keep queue-length inputs near O(1)


def _state_vector(task, nodes):
    type_onehot = (1.0, 0.0) if task.task_type == TaskType.MICROSERVICE else (0.0, 1.0)
    queues = tuple(nodes[n].queue_length / QUEUE_NORM for n in OFFLOAD_TARGETS)
    utils = tuple(nodes[n].utilization for n in OFFLOAD_TARGETS)
    return np.array(type_onehot + queues + utils, dtype=np.float32)


class ReplayBuffer:
    """
    A fixed-capacity circular buffer backed by preallocated NumPy arrays.

    WHY not a collections.deque: random.sample() on a deque is O(n) per
    element it draws (deques don't support fast random access), so
    sampling a batch of 32 from a buffer of thousands, once per decision,
    across ~100,000+ decisions in a training run, turns into a serious
    bottleneck. Preallocated NumPy arrays give O(1) inserts and a single
    vectorized fancy-index for the whole batch.
    """

    def __init__(self, capacity: int, state_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.rng = rng
        self.size = 0
        self.ptr = 0

    def push(self, s, a, r, ns):
        self.states[self.ptr] = s
        self.actions[self.ptr] = a
        self.rewards[self.ptr] = r
        self.next_states[self.ptr] = ns
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return self.states[idx], self.actions[idx], self.rewards[idx], self.next_states[idx]

    def __len__(self):
        return self.size


class DQNScheduler(BaseScheduler):
    name = "DQN (RL)"

    def __init__(self, cfg: SimConfig, epsilon: float = 0.2, training: bool = True,
                 net: SimpleMLP = None, target_net: SimpleMLP = None,
                 buffer: ReplayBuffer = None, rng: random.Random = None, np_rng=None,
                 gamma: float = 0.95, batch_size: int = 32, sync_every: int = 200,
                 lr: float = 1e-3, buffer_capacity: int = 20_000, use_sla_floor: bool = False):
        self.cfg = cfg
        self.epsilon = epsilon
        self.training = training
        self.rng = rng if rng is not None else random.Random(0)
        self.np_rng = np_rng if np_rng is not None else np.random.default_rng(0)
        self.gamma = gamma
        self.batch_size = batch_size
        self.sync_every = sync_every
        self.lr = lr

        hidden = 32
        self.net = net if net is not None else SimpleMLP([STATE_DIM, hidden, hidden, ACTION_DIM], self.np_rng)
        self.target_net = target_net if target_net is not None else self.net.copy()
        self.buffer = buffer if buffer is not None else ReplayBuffer(buffer_capacity, STATE_DIM, self.np_rng)

        self._pending = None  # (state, action, reward)
        self._step_count = 0
        self.sla_floor = SLAFloor() if use_sla_floor else None

    def _predicted_reward(self, task, nodes, action_idx):
        """Identical formula to OracleScheduler / QLearningScheduler, for
        a fair three-way comparison."""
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
        state = _state_vector(task, nodes)

        if self.training and self.rng.random() < self.epsilon:
            action = self.rng.randrange(ACTION_DIM)
        else:
            q_values = self.net.forward(state[np.newaxis, :])
            action = int(np.argmax(q_values[0]))

        reward = self._predicted_reward(task, nodes, action)

        if self.training:
            if self._pending is not None:
                prev_state, prev_action, prev_reward = self._pending
                self.buffer.push(prev_state, prev_action, prev_reward, state)
                self._train_step()
            self._step_count += 1
            if self._step_count % self.sync_every == 0:
                self.target_net.load_from(self.net)

        self._pending = (state, action, reward)
        return OFFLOAD_TARGETS[action]

    def _train_step(self):
        if len(self.buffer) < self.batch_size:
            return
        states, actions, rewards, next_states = self.buffer.sample(self.batch_size)

        # Standard DQN target: r + gamma * max_a' Q_target(s', a')
        next_q = self.target_net.forward(next_states)
        target_values = rewards + self.gamma * np.max(next_q, axis=1)

        q_pred, activations, zs = self.net.forward(states, cache=True)
        grad_output = np.zeros_like(q_pred)
        # Only the taken action's Q-value contributes to the loss
        # (standard DQN masking); MSE gradient is 2*(pred - target),
        # the constant folds into the learning rate.
        grad_output[np.arange(self.batch_size), actions] = (
            q_pred[np.arange(self.batch_size), actions] - target_values
        )
        self.net.backward(activations, zs, grad_output, lr=self.lr)

    def freeze(self):
        """Return a frozen, evaluation-only copy: no exploration, no
        further learning."""
        return DQNScheduler(self.cfg, training=False, net=self.net.copy(), rng=self.rng, np_rng=self.np_rng)