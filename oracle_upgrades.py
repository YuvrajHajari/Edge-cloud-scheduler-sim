"""
oracle_upgrades.py
====================
Two refinements to the myopic OracleScheduler, each targeting a specific,
previously-measured failure mode rather than a hypothetical one.

URGENCY-WEIGHTED ORACLE
The plain oracle weighs latency and energy by a task's TYPE (microservice
vs. AI task) but never by how much deadline slack that specific task has
left right now. This version multiplies the latency term by an urgency
factor that grows as remaining slack shrinks, so a microservice that is
about to miss its deadline is treated as more urgent than one with plenty
of room, even if the two are otherwise identical.

BATCH-WINDOW ORACLE
Section VIII of the accompanying paper found that under heavy overload,
the plain oracle's per-task, fully independent decisions can correlate:
several tasks arriving close together each independently decide the same
node looks best, and pile onto it before any of them see the others'
choice. This version keeps a short rolling count of how many tasks have
already been committed to each node in the last few milliseconds, and adds
a small penalty proportional to that count when scoring a candidate node,
so a node that already absorbed several recent commitments looks less
attractive to the next decision even before its queue has had time to
reflect that. This is a streaming approximation of a true joint batch
assignment (which would need to buffer and jointly solve a window of
arrivals, a larger architectural change), not the full optimization, but
it targets the exact correlated pile-up mechanism identified empirically.
"""

from collections import deque, defaultdict

from config import SimConfig, offload_targets
from schedulers import BaseScheduler


class UrgencyWeightedOracle(BaseScheduler):
    name = "Oracle (Urgency-Weighted)"

    def __init__(self, cfg: SimConfig, urgency_gain: float = 3.0):
        self.cfg = cfg
        self.urgency_gain = urgency_gain

    def choose_node(self, task, nodes: dict) -> str:
        now = task.arrival_time_ms
        best_node, best_cost = None, float("inf")

        for name in offload_targets(nodes):
            node = nodes[name]
            spec = node.effective_spec()

            tx_delay = task.transmission_delay_ms(spec)
            predicted_arrival = now + tx_delay
            earliest_core_free = min(node.core_free_times)
            predicted_start = max(predicted_arrival, earliest_core_free)
            proc_delay = task.processing_delay_ms(spec)

            predicted_latency = (predicted_start - now) + proc_delay
            predicted_energy = (task.processing_energy_mj(spec)
                                 + task.transmission_energy_mj(spec, tx_delay))

            # Urgency: how much of the task's deadline budget this
            # candidate would already consume. A task with little slack
            # left gets its latency term amplified, so the oracle starts
            # actively avoiding marginal-but-risky choices for tasks that
            # cannot afford them, rather than treating every microservice
            # as equally urgent regardless of how close it already is to
            # missing its deadline.
            slack_fraction = max(0.0, 1.0 - (predicted_latency / task.deadline_ms))
            urgency = 1.0 + self.urgency_gain * (1.0 - slack_fraction)

            predicted_cost = (task.gamma_t * urgency * (predicted_latency / self.cfg.latency_norm_ms)
                               + task.gamma_e * (predicted_energy / self.cfg.energy_norm_mj))

            if predicted_cost < best_cost:
                best_cost = predicted_cost
                best_node = name

        return best_node


class BatchWindowOracle(BaseScheduler):
    name = "Oracle (Batch-Window)"

    def __init__(self, cfg: SimConfig, window_ms: float = 40.0, pileup_penalty: float = 4.0):
        self.cfg = cfg
        self.window_ms = window_ms
        self.pileup_penalty = pileup_penalty
        # per-node deque of recent commit timestamps
        self._recent_commits = defaultdict(deque)

    def _recent_commit_count(self, name, now):
        dq = self._recent_commits[name]
        while dq and now - dq[0] > self.window_ms:
            dq.popleft()
        return len(dq)

    def choose_node(self, task, nodes: dict) -> str:
        now = task.arrival_time_ms
        best_node, best_cost = None, float("inf")

        for name in offload_targets(nodes):
            node = nodes[name]
            spec = node.effective_spec()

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

            # Correlated-pileup guard: penalize a node proportionally to
            # how many OTHER tasks were just committed to it in the last
            # `window_ms`, discouraging the next near-simultaneous
            # decision from piling onto the same node before its queue
            # state has had a chance to reflect those commitments.
            recent = self._recent_commit_count(name, now)
            predicted_cost *= (1.0 + self.pileup_penalty * recent)

            if predicted_cost < best_cost:
                best_cost = predicted_cost
                best_node = name

        self._recent_commits[best_node].append(now)
        return best_node