"""Diagnostic behind the S11 miss-location statement in Section VII-E.

    python paper/diagnose_s11.py   ->  paper/tables/s11_diagnostic.json

Reruns Reservation-EFT and ES run 1 on S11 with evaluation seeds 1000-1005
(deterministic: identical to the corresponding rows of results/v2/final.csv)
and counts microservice deadline misses by arrival window and serving node.
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from config import TaskType  # noqa: E402
from policies import REGISTRY  # noqa: E402
from scenarios import SUITE_BY_NAME  # noqa: E402
from simulator import NetworkSimulator  # noqa: E402

SEEDS = range(1000, 1006)
sc = SUITE_BY_NAME["S11_compound"]
out = {}
for pol in ("reservation_eft", "es_rule_run1", "reservation_eft_backlog", "es_rule_run0"):
    window, node, misses, n_micro = Counter(), Counter(), 0, 0
    dispatched_in_window, ai_in_window = Counter(), Counter()
    for seed in SEEDS:
        sim = NetworkSimulator(REGISTRY[pol](sc.cfg), seed=seed, **sc.sim_kwargs())
        sim.run()
        for t in sim.arrived_tasks:
            if t.task_type != TaskType.MICROSERVICE:
                if 8000 <= t.arrival_time_ms < 13000:
                    ai_in_window[t.assigned_node or "unfinished"] += 1
                continue
            n_micro += 1
            if 8000 <= t.arrival_time_ms < 13000:
                dispatched_in_window[t.assigned_node or "unfinished"] += 1
            if not t.deadline_met:
                misses += 1
                a = t.arrival_time_ms
                window["before_8s" if a < 8000 else ("8_to_13s" if a < 13000 else "after_13s")] += 1
                node[t.assigned_node or "unfinished"] += 1
    out[pol] = dict(seeds=list(SEEDS), microservices=n_micro, micro_misses=misses,
                    by_arrival_window=dict(window), by_node=dict(node),
                    micro_dispatched_8_to_13s=dict(dispatched_in_window),
                    ai_dispatched_8_to_13s=dict(ai_in_window))
    print(pol, out[pol])
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
with open(os.path.join(HERE, "tables", "s11_diagnostic.json"), "w") as f:
    json.dump(out, f, indent=1)
