"""
learned_rule.py
===============
A learned, interpretable dispatching rule optimised end-to-end by Evolution
Strategies (train_es.py).

Policy
    For an arriving task, every candidate node n gets a linear score
        score(n) = w_type . phi(task, n)
    and the task goes to argmin_n score(n). w_type is a separate weight
    vector for microservices and for AI tasks (2 x N_PHI parameters).

Features phi(task, n) -- all computed from live state, topology-agnostic:
    0  lat_ratio       priority-aware predicted latency / deadline (clipped 5)
    1  lateness        max(0, lat_ratio - 1)
    2  edge_late85     1 if n is an edge and lat_ratio > 0.85
    3  energy          predicted energy / energy_norm
    4  is_cloud
    5  micro_backlog   pending microservices per available core (after placing)
    6  ai_occupancy    AI tasks running+pending per available core (after placing)
    7  edge_resv_lt1   1 if n is an edge and placing leaves < 1 core free of AI work
    8  edge_resv_lt3   1 if n is an edge and placing leaves < 3 cores free of AI work
    9  degraded        1 - available_cores / cores   (capacity lost to failure)

Initialisations
    THETA_NAIVE  plain earliest-finish with a lateness penalty: ES must
                 discover any externality term itself (ablation).
    THETA_HEUR   reproduces the tuned Reservation-EFT heuristic (large
                 weights on the indicator features 2/7/8 for AI tasks). ES
                 started here searches for improvements ON the strong
                 heuristic; this initialisation is disclosed in the paper.

Why this is the right learned object here: features 4-6 expose the delay
a placement IMPOSES on other tasks (the externality that made myopic
policies collapse), and ES optimises the true system objective over whole
episodes, so the weights on those features are learned from the system-level
consequence rather than from a hand-made penalty or a noisy value-difference.
The learned weights are directly readable in the paper.
"""

import numpy as np

from config import NodeType, TaskType, offload_targets
from schedulers import BaseScheduler
from predictor import predict_start_ms

N_PHI = 10
FEATURES = ["lat_ratio", "lateness", "edge_late85", "energy", "is_cloud", "micro_backlog",
            "ai_occupancy", "edge_resv_lt1", "edge_resv_lt3", "degraded"]

THETA_NAIVE = np.array([1.0, 5.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,     # microservice
                        1.0, 5.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])    # AI task
THETA_HEUR = np.array([1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,      # micro: earliest finish
                       0.3, 5.0, 10.0, 0.3, 0.0, 0.0, 0.0, 10.0, 10.0, 0.0])  # AI: reservation-gated
THETA0 = THETA_HEUR


def phi(task, node, now, cfg):
    spec = node.effective_spec()
    tx = task.transmission_delay_ms(spec)
    proc = task.processing_delay_ms(spec)
    pr = 0 if task.task_type == TaskType.MICROSERVICE else 1
    start = predict_start_ms(node, now, now + tx, pr, horizon_ms=now + 6.0 * task.deadline_ms)
    lat = (start - now) + proc
    ratio = min(lat / task.deadline_ms, 5.0)
    energy = (task.processing_energy_mj(spec) + task.transmission_energy_mj(spec, tx)) / cfg.energy_norm_mj
    avail = max(1, node.available_cores)
    pm, pa = node.pending_n
    rm, ra = node.running_count
    ai_after = ra + pa + (1 if pr == 1 else 0)
    micro_after = pm + (1 if pr == 0 else 0)
    is_cloud = 1.0 if spec.node_type == NodeType.CLOUD_SERVER else 0.0
    is_edge = 1.0 - is_cloud
    free_of_ai = node.available_cores - ai_after
    return [ratio, max(0.0, ratio - 1.0), is_edge * (1.0 if ratio > 0.85 else 0.0), energy, is_cloud,
            min(micro_after / avail, 10.0), min(ai_after / avail, 10.0),
            is_edge * (1.0 if free_of_ai < 1 else 0.0), is_edge * (1.0 if free_of_ai < 3 else 0.0),
            1.0 - node.available_cores / node.spec.cores]


class LearnedRule(BaseScheduler):
    name = "Learned rule (ES)"

    def __init__(self, cfg, theta=None):
        self.cfg = cfg
        self.theta = np.asarray(THETA0 if theta is None else theta, dtype=float)
        self.w = (self.theta[:N_PHI], self.theta[N_PHI:])

    def choose_node(self, task, nodes):
        now = task.arrival_time_ms
        w = self.w[0] if task.task_type == TaskType.MICROSERVICE else self.w[1]
        best, best_s = None, float("inf")
        for n in offload_targets(nodes):
            f = phi(task, nodes[n], now, self.cfg)
            s = sum(wi * fi for wi, fi in zip(w, f))
            if s < best_s:
                best, best_s = n, s
        return best
