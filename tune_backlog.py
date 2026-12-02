"""
tune_backlog.py
===============
POST-HOC ABLATION (2026-12-02). Tunes the single backlog weight beta of
baselines_v2.ReservationEFTBacklog on TRAINING-distribution scenarios
(train_afterstate.sample_training_scenario, tuning seeds 30_000+, the same
generator and seed range used to tune Reservation-EFT), never on the
evaluation suite. Uses the corrected objective (metrics.objective).

    python tune_backlog.py --procs 10
"""

import argparse
import json
import os
import random
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
BETAS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]
N_SCEN = 32


def _job(args):
    beta, i = args
    sys.path.insert(0, ROOT)
    from train_afterstate import sample_training_scenario
    from baselines_v2 import ReservationEFTBacklog
    from simulator import NetworkSimulator
    from metrics import objective
    rng = random.Random(30_000 + i)
    cfg, dis, links = sample_training_scenario(rng)
    sim = NetworkSimulator(ReservationEFTBacklog(cfg, reserve=3, margin=0.85, beta=beta), cfg,
                           seed=30_000 + i, disruptions=dis, link_events=links)
    sim.run()
    return beta, i, objective(sim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v2", "tune_reservation_eft_backlog.json"))
    a = ap.parse_args()
    jobs = [(b, i) for b in BETAS for i in range(N_SCEN)]
    scores = {}
    with Pool(a.procs) as pool:
        for b, i, obj in pool.imap_unordered(_job, jobs):
            scores.setdefault(b, {})[i] = obj
    base = scores[0.0]
    table = []
    for b in BETAS:
        v = scores[b]
        mean = sum(v.values()) / len(v)
        rel = 100 * sum(v[i] - base[i] for i in v) / sum(base.values())
        table.append({"beta": b, "objective": mean, "rel_vs_beta0_pct": rel})
        print(f"beta={b:<5} mean objective={mean:.4f}  vs beta=0: {rel:+.2f}%")
    best = min(table, key=lambda r: r["objective"])
    print(f"BEST: beta={best['beta']}")
    with open(a.out, "w") as f:
        json.dump({"best": best, "grid": table, "n_scenarios": N_SCEN, "seeds": "30000+i"}, f, indent=1)


if __name__ == "__main__":
    main()
