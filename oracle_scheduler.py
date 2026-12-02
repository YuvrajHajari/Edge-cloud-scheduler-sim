"""
oracle_scheduler.py
====================
A practical upper-bound ("oracle") scheduler, used purely as a ceiling to
measure how much headroom is left for the RL agent -- NOT proposed as a
deployable policy itself.

IMPORTANT CAVEAT (read before citing this as "optimal" in your report):
This is a *myopic* oracle with perfect current-state visibility, not the
true joint-optimal solution. Paper 3 proves the equivalent joint task
scheduling problem (their P1) is NP-hard via reduction to the generalized
assignment problem -- so computing the actual global optimum for a live
stream of tasks is intractable, and no baseline in this project (or in any
of the five base papers) attempts it directly either; they all turn to
learning-based approximations for exactly this reason.

What THIS oracle does instead: for each arriving task, it looks at the
TRUE current state of every candidate node (exact per-core free times,
not just a queue-length proxy) and picks whichever node minimizes the
task's OWN predicted joint cost, ignoring the effect that choice has on
tasks that haven't arrived yet. This is a strictly stronger and more
honest baseline than Greedy-Shortest-Queue (which only sees queue counts,
not how fast each node will actually clear them), while remaining cheap
enough to run in real time -- making it a fair "how good could a
perfectly-informed but still myopic policy be?" ceiling for the RL agent
to aim at or exceed (an RL agent CAN beat a myopic oracle, precisely by
learning to account for downstream/future effects a myopic policy ignores).
"""

from config import SimConfig, offload_targets
from schedulers import BaseScheduler


class OracleScheduler(BaseScheduler):
    name = "Oracle (Myopic Upper Bound)"

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg

    def choose_node(self, task, nodes: dict) -> str:
        now = task.arrival_time_ms  # scheduling decision happens at arrival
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

            if predicted_cost < best_cost:
                best_cost = predicted_cost
                best_node = name

        return best_node