"""
compute_lower_bound.py
======================
For every (scenario, eval seed): the fraction of tasks that would miss their
deadline EVEN WITH ZERO QUEUEING on their best node (min over nodes of
transmission + processing, using the live link state at arrival). No policy
can do better than this, so it bounds the achievable miss rate and shows how
much of each baseline's misses are avoidable at all.

The arrival sequence is policy-independent for a given seed (scheduler
RNGs are separate from the workload RNG), so one pass per (scenario, seed)
suffices.
"""

import csv
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))


def _job(args):
    scenario_name, seed = args
    sys.path.insert(0, ROOT)
    from scenarios import SUITE_BY_NAME
    from simulator import NetworkSimulator
    from schedulers import TypeAwareStaticScheduler
    from baselines_v2 import lower_bound_latency
    from config import TaskType

    class Probe(TypeAwareStaticScheduler):
        def __init__(self):
            super().__init__()
            self.lb = []

        def choose_node(self, task, nodes):
            self.lb.append((task.task_type, lower_bound_latency(task, nodes) > task.deadline_ms))
            return super().choose_node(task, nodes)

    sc = SUITE_BY_NAME[scenario_name]
    p = Probe()
    NetworkSimulator(p, seed=seed, **sc.sim_kwargs()).run()

    def rate(tt=None):
        xs = [m for (t, m) in p.lb if tt is None or t == tt]
        return sum(xs) / len(xs) if xs else float("nan")

    return dict(scenario=scenario_name, seed=seed, lb_miss_rate=rate(),
                lb_miss_rate_micro=rate(TaskType.MICROSERVICE), lb_miss_rate_ai=rate(TaskType.AI_TASK))


def main():
    sys.path.insert(0, ROOT)
    from scenarios import SUITE, EVAL_SEEDS
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    jobs = [(s.name, seed) for s in SUITE for seed in EVAL_SEEDS]
    with Pool(procs) as pool:
        rows = sorted(pool.map(_job, jobs), key=lambda r: (r["scenario"], r["seed"]))
    out = os.path.join(ROOT, "results", "v2", "lower_bound.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
