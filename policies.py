"""
policies.py
===========
Single registry of every evaluated policy: name -> factory(cfg) -> scheduler.
Every experiment (suite runner, figures, tests) builds policies through this
registry, so a policy name in a results table always means exactly one
piece of code.
"""

import os
import pickle
import random
from collections import defaultdict
from functools import lru_cache

import numpy as np

from schedulers import (RoundRobinScheduler, RandomScheduler,
                        GreedyShortestQueueScheduler, TypeAwareStaticScheduler)
from oracle_scheduler import OracleScheduler
from oracle_upgrades import BatchWindowOracle
from q_learning_scheduler import QLearningScheduler
from dqn_scheduler import DQNScheduler
from gated_controller import GatedController

ROOT = os.path.dirname(os.path.abspath(__file__))


@lru_cache(maxsize=None)
def _legacy_q_raw():
    with open(os.path.join(ROOT, "trained_q_table.pkl"), "rb") as f:
        return pickle.load(f)


def _legacy_q():
    q = defaultdict(lambda: np.zeros(3))
    q.update(_legacy_q_raw())
    return q


@lru_cache(maxsize=None)
def _legacy_dqn():
    with open(os.path.join(ROOT, "trained_dqn_net.pkl"), "rb") as f:
        return pickle.load(f)


REGISTRY = {
    # --- static baselines
    "round_robin": lambda cfg: RoundRobinScheduler(),
    "random": lambda cfg: RandomScheduler(random.Random(0)),
    "greedy_queue": lambda cfg: GreedyShortestQueueScheduler(),
    "type_aware": lambda cfg: TypeAwareStaticScheduler(),
    # --- legacy model-based / learned (original repo, unchanged logic)
    "oracle_myopic_fifo": lambda cfg: OracleScheduler(cfg),
    "oracle_batchwindow": lambda cfg: BatchWindowOracle(cfg),
    "q_legacy": lambda cfg: QLearningScheduler(cfg, training=False, q_table=_legacy_q(), rng=random.Random(0)),
    "dqn_legacy": lambda cfg: DQNScheduler(cfg, training=False, net=_legacy_dqn(), rng=random.Random(0)),
    "gated_legacy": lambda cfg: GatedController(
        TypeAwareStaticScheduler(),
        QLearningScheduler(cfg, training=False, q_table=_legacy_q(), rng=random.Random(0))),
}


from baselines_v2 import PriorityAwareOracle, ReservationEFT, ReservationEFTBacklog  # noqa: E402

REGISTRY.update({
    # --- v2 baselines
    "oracle_myopic_pa": lambda cfg: PriorityAwareOracle(cfg),
    # reserve/margin tuned on training-distribution scenarios only
    # (tune_baselines.py -> results/v2/tune_reservation_eft.json)
    "reservation_eft": lambda cfg: ReservationEFT(cfg, reserve=3, margin=0.85),
    # POST-HOC ablation (2026-12-02): one hand-written backlog term suggested by
    # the ES weights; beta tuned on training scenarios only
    # (tune_backlog.py -> results/v2/tune_reservation_eft_backlog.json)
    "reservation_eft_backlog": lambda cfg: ReservationEFTBacklog(cfg, reserve=3, margin=0.85, beta=0.1),
})


def _es_rule(run):
    from learned_rule import LearnedRule
    theta = np.load(os.path.join(ROOT, "models", f"es_rule_heur_run{run}.npy"))
    return lambda cfg: LearnedRule(cfg, theta)


for _run in (0, 1, 2):
    if os.path.exists(os.path.join(ROOT, "models", f"es_rule_heur_run{_run}.npy")):
        REGISTRY[f"es_rule_run{_run}"] = _es_rule(_run)


def register(name, factory):
    REGISTRY[name] = factory


def make(name, cfg):
    return REGISTRY[name](cfg)
