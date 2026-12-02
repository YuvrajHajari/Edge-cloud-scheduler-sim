"""
experiment_queueing_validation.py
=================================
Reports measured vs closed-form mean waiting times (Pollaczek-Khinchine
M/G/1 FIFO; Cobham M/G/1 two-class non-preemptive priority) using the same
configurations as tests/test_queueing_theory.py, and writes
results/v2/queueing_validation.csv. The test asserts tolerances; this
script records the actual numbers cited in the paper.
"""

import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import config  # noqa: E402
from config import TaskType  # noqa: E402
import test_queueing_theory as Q  # noqa: E402


def main():
    saved = dict(config.TASK_PROFILES)
    config.TASK_PROFILES[TaskType.MICROSERVICE] = Q.MICRO
    config.TASK_PROFILES[TaskType.AI_TASK] = Q.AI
    rows = []
    try:
        es, es2 = Q._moments(2.0, 6.0)
        lam = 0.15
        theory = lam * es2 / (2 * (1 - lam * es))
        sim = Q._mean_waits(lam, 0.0)[TaskType.MICROSERVICE]
        rows.append(dict(check="Pollaczek-Khinchine M/G/1 FIFO", rho=lam * es, theory_ms=theory, sim_ms=sim))

        lm, la = 0.10, 0.015
        esm, es2m = Q._moments(2.0, 6.0)
        esa, es2a = Q._moments(10.0, 30.0)
        rm, ra = lm * esm, la * esa
        w0 = (lm * es2m + la * es2a) / 2
        w = Q._mean_waits(lm, la)
        rows.append(dict(check="Cobham priority, class 0 (microservice)", rho=rm + ra,
                         theory_ms=w0 / (1 - rm), sim_ms=w[TaskType.MICROSERVICE]))
        rows.append(dict(check="Cobham priority, class 1 (AI)", rho=rm + ra,
                         theory_ms=w0 / ((1 - rm) * (1 - rm - ra)), sim_ms=w[TaskType.AI_TASK]))
    finally:
        config.TASK_PROFILES.clear()
        config.TASK_PROFILES.update(saved)
    for r in rows:
        r["rel_error"] = (r["sim_ms"] - r["theory_ms"]) / r["theory_ms"]
        print(f"{r['check']:42s} rho={r['rho']:.2f}  theory={r['theory_ms']:.3f} ms  "
              f"sim={r['sim_ms']:.3f} ms  error={100 * r['rel_error']:+.2f}%")
    out = os.path.join(ROOT, "results", "v2", "queueing_validation.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote -> {out}")


if __name__ == "__main__":
    main()
