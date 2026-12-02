"""
baselines_v2.py
===============
Stronger, correctly-specified baselines for the v2 benchmark.

PriorityAwareOracle
    The legacy myopic oracle with ONE fix: completion times are predicted by
    replaying the node's real non-preemptive priority discipline
    (predictor.py) instead of a FIFO projection. Still myopic: it minimises
    the arriving task's OWN predicted cost and ignores the delay it imposes
    on others. Isolates "wrong cost model" from "myopia" as causes of the
    legacy oracle's collapse.

ReservationEFT
    A deliberately strong, hand-designed heuristic so the learned policy is
    compared against the best rule we can write, not a strawman:
      * microservices -> node with earliest priority-aware predicted finish;
      * AI tasks -> cloud by default; an AI task may use an edge only if
        (a) its priority-aware predicted latency meets its deadline with a
            safety margin, AND
        (b) after placing it, at least `reserve` cores on that edge remain
            free of AI work (core reservation protects microservices from
            non-preemptive head-of-line blocking -- the externality that
            breaks myopic policies).
      Among feasible options the lowest predicted cost wins. `reserve` and
      `margin` are tuned on TRAINING scenarios only (see tune_baselines.py).

lower_bound_latency
    Per-task latency lower bound: min over nodes of (transmission +
    processing) with zero queueing. No policy can beat it; it replaces the
    legacy "oracle" as the performance ceiling.
"""

from config import TaskType, offload_targets, edge_targets
from schedulers import BaseScheduler
from predictor import predict


def _cost(task, cfg, latency, energy):
    return task.gamma_t * latency / cfg.latency_norm_ms + task.gamma_e * energy / cfg.energy_norm_mj


class PriorityAwareOracle(BaseScheduler):
    name = "Oracle (myopic, priority-aware)"

    def __init__(self, cfg):
        self.cfg = cfg

    def choose_node(self, task, nodes):
        now = task.arrival_time_ms
        best, best_c = None, float("inf")
        for n in offload_targets(nodes):
            lat, en, _, _ = predict(task, nodes[n], now)
            c = _cost(task, self.cfg, lat, en)
            if c < best_c:
                best, best_c = n, c
        return best


class ReservationEFT(BaseScheduler):
    name = "Reservation-EFT (strong heuristic)"

    def __init__(self, cfg, reserve: int = 2, margin: float = 0.85):
        self.cfg = cfg
        self.reserve = reserve
        self.margin = margin

    def choose_node(self, task, nodes):
        now = task.arrival_time_ms
        targets = offload_targets(nodes)
        if task.task_type == TaskType.MICROSERVICE:
            best, best_f = None, float("inf")
            for n in targets:
                lat, en, _, _ = predict(task, nodes[n], now)
                if lat < best_f:
                    best, best_f = n, lat
            return best

        # AI task: cloud unless an edge is deadline-feasible AND keeps cores reserved.
        clouds = [n for n in targets if n not in edge_targets(nodes)]
        options = []
        for n in clouds:
            lat, en, _, _ = predict(task, nodes[n], now)
            options.append((lat > task.deadline_ms, _cost(task, self.cfg, lat, en), n))
        for n in edge_targets(nodes):
            node = nodes[n]
            ai_load = node.running_count[1] + node.pending_count(1) + 1
            if node.available_cores - ai_load < self.reserve:
                continue
            lat, en, _, _ = predict(task, node, now)
            if lat <= self.margin * task.deadline_ms:
                options.append((False, _cost(task, self.cfg, lat, en), n))
        options.sort()
        return options[0][2]


class ReservationEFTBacklog(ReservationEFT):
    """POST-HOC ABLATION (added 2026-12-02, after the ES results were seen).

    Reservation-EFT with one hand-written term taken from the weight that all
    three ES runs learned consistently: microservices are scored by
        predicted_latency / deadline + beta * (pending microservices + 1) / available cores
    instead of predicted latency alone. AI placement is unchanged. beta = 0
    reproduces ReservationEFT exactly. beta is tuned on training scenarios only
    (tune_backlog.py), never on the evaluation suite.
    """
    name = "Reservation-EFT + backlog term (post-hoc ablation)"

    def __init__(self, cfg, reserve: int = 3, margin: float = 0.85, beta: float = 0.0):
        super().__init__(cfg, reserve=reserve, margin=margin)
        self.beta = beta

    def choose_node(self, task, nodes):
        if task.task_type != TaskType.MICROSERVICE or self.beta == 0.0:
            return super().choose_node(task, nodes)
        now = task.arrival_time_ms
        best, best_s = None, float("inf")
        for n in offload_targets(nodes):
            node = nodes[n]
            lat, _, _, _ = predict(task, node, now)
            backlog = (node.pending_count(0) + 1) / max(1, node.available_cores)
            s = lat / task.deadline_ms + self.beta * backlog
            if s < best_s:
                best, best_s = n, s
        return best


def lower_bound_latency(task, nodes):
    """min over offload targets of (tx + proc) with zero queueing."""
    best = float("inf")
    for n in offload_targets(nodes):
        spec = nodes[n].effective_spec()
        best = min(best, task.transmission_delay_ms(spec) + task.processing_delay_ms(spec))
    return best
