"""
experiment_predictor_accuracy.py
================================
Measures how well each completion-time model predicts the REAL queueing wait
a task experiences: the legacy FIFO projection (node.core_free_times, used by
the legacy oracle and as the legacy RL reward) vs the priority-aware replay
(predictor.py). Policies that mix task classes on the same node are used,
since that is where the two models differ.

Writes results/v2/predictor_accuracy.csv.
"""

import csv
import os
import statistics as st

from config import DEFAULT_SIM_CONFIG, TaskType, scaled_config
from oracle_scheduler import OracleScheduler
from predictor import predict_start_ms
from schedulers import BaseScheduler, GreedyShortestQueueScheduler
from simulator import NetworkSimulator

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = [5, 6, 7]


class Probe(BaseScheduler):
    def __init__(self, inner):
        self.inner, self.rec = inner, {}

    def choose_node(self, task, nodes):
        n = self.inner.choose_node(task, nodes)
        node = nodes[n]
        now = task.arrival_time_ms
        tx = task.transmission_delay_ms(node.effective_spec())
        pr = 0 if task.task_type == TaskType.MICROSERVICE else 1
        new = predict_start_ms(node, now, now + tx, pr)
        old = max(now + tx, min(node.core_free_times))
        self.rec[task.task_id] = (new, old, now + tx)
        return n


def main():
    rows = []
    for label, mult, make in [("greedy_queue", 1.0, lambda c: GreedyShortestQueueScheduler()),
                              ("greedy_queue", 1.5, lambda c: GreedyShortestQueueScheduler()),
                              ("oracle_myopic_fifo", 2.0, lambda c: OracleScheduler(c))]:
        cfg = scaled_config(DEFAULT_SIM_CONFIG, mult)
        for tt in (TaskType.MICROSERVICE, TaskType.AI_TASK):
            en, eo, ex = [], [], []
            for seed in SEEDS:
                p = Probe(make(cfg))
                tasks = NetworkSimulator(p, cfg, seed=seed).run()
                for t in tasks:
                    if t.task_type != tt:
                        continue
                    new, old, arr = p.rec[t.task_id]
                    actual = arr + t.queue_delay_ms
                    en.append(abs(new - actual))
                    eo.append(abs(old - actual))
                    ex.append(abs(new - actual) < 1e-6)
            rows.append(dict(policy=label, load=mult, task_type=tt.name, n=len(en),
                             mae_priority_aware_ms=st.mean(en), mae_legacy_fifo_ms=st.mean(eo),
                             exact_fraction_priority_aware=sum(ex) / len(ex)))
            print(rows[-1])
    out = os.path.join(ROOT, "results", "v2", "predictor_accuracy.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote -> {out}")


if __name__ == "__main__":
    main()
