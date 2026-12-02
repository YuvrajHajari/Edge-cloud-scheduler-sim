"""
Golden per-task fingerprints captured from the ORIGINAL code (commit 5177d03)
and re-verified against the v2 engine. Any change to the simulator that
alters a legacy result -- even one task's latency in the 9th decimal --
fails here. This is what lets the paper report legacy numbers and v2
numbers from one codebase.
"""
import hashlib
import os
import pickle
import random
from collections import defaultdict

import numpy as np
import pytest

from config import DEFAULT_SIM_CONFIG, scaled_config
from simulator import NetworkSimulator
from schedulers import TypeAwareStaticScheduler, RoundRobinScheduler
from oracle_scheduler import OracleScheduler
from q_learning_scheduler import QLearningScheduler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fingerprint(tasks):
    h = hashlib.sha256()
    for t in tasks:
        h.update(repr((t.task_type.name, round(t.arrival_time_ms, 9), t.assigned_node,
                       round(t.total_latency_ms, 9), round(t.energy_mj, 9))).encode())
    return len(tasks), h.hexdigest()[:16]


def _q():
    with open(os.path.join(ROOT, "trained_q_table.pkl"), "rb") as f:
        raw = pickle.load(f)
    q = defaultdict(lambda: np.zeros(3))
    q.update(raw)
    return q


CASES = [
    ("RR@1.0", 1.0, lambda cfg: RoundRobinScheduler(), None, (10204, "dda58ab4f384c118")),
    ("TA@1.0", 1.0, lambda cfg: TypeAwareStaticScheduler(), None, (10657, "4fb5c53af5de9ede")),
    ("Oracle@2.0", 2.0, lambda cfg: OracleScheduler(cfg), None, (20542, "6371cb9b823a730a")),
    ("Q@1.0", 1.0, lambda cfg: QLearningScheduler(cfg, training=False, q_table=_q(), rng=random.Random(0)),
     None, (10658, "60ca86b8f81742bb")),
    ("Oracle@dual", 1.0, lambda cfg: OracleScheduler(cfg),
     [("edge_1", 8000.0, 13000.0, 1), ("edge_2", 8000.0, 13000.0, 1)], (10658, "a3ea7cd91a1446ed")),
    ("Qtrain", 1.0, lambda cfg: QLearningScheduler(cfg, training=True, epsilon=0.2, rng=random.Random(3)),
     None, (10620, "a756ecdc47eee412")),
]


@pytest.mark.parametrize("label,mult,make,dis,expected", CASES, ids=[c[0] for c in CASES])
def test_legacy_fingerprint(label, mult, make, dis, expected):
    cfg = scaled_config(DEFAULT_SIM_CONFIG, mult)
    tasks = NetworkSimulator(make(cfg), cfg, seed=11, disruptions=dis).run()
    assert fingerprint(tasks) == expected
