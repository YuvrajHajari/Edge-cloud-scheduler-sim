"""
tune_baselines.py
=================
Grid-search the Reservation-EFT heuristic's two knobs (reserve, margin) on
TRAINING-distribution scenarios (train_afterstate.sample_training_scenario,
tuning seeds 30_000+), never on the evaluation suite. Gives the strong
heuristic the same benefit of tuning the learned agent gets from model
selection, so the comparison is fair.

    python tune_baselines.py --procs 4
"""

import argparse
import itertools
import json
import os
import random
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
RESERVES = [0, 1, 2, 3]
MARGINS = [0.7, 0.85, 1.0]
N_SCEN = 16


def _job(args):
    reserve, margin, i = args
    sys.path.insert(0, ROOT)
    from train_afterstate import sample_training_scenario, episode_objective
    from baselines_v2 import ReservationEFT
    from simulator import NetworkSimulator
    rng = random.Random(30_000 + i)
    cfg, dis, links = sample_training_scenario(rng)
    sim = NetworkSimulator(ReservationEFT(cfg, reserve=reserve, margin=margin), cfg,
                           seed=30_000 + i, disruptions=dis, link_events=links)
    sim.run()
    return reserve, margin, i, episode_objective(sim, cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v2", "tune_reservation_eft.json"))
    a = ap.parse_args()
    jobs = [(r, m, i) for r, m in itertools.product(RESERVES, MARGINS) for i in range(N_SCEN)]
    scores = {}
    with Pool(a.procs) as pool:
        for r, m, i, obj in pool.imap_unordered(_job, jobs):
            scores.setdefault((r, m), []).append(obj)
    table = sorted(((sum(v) / len(v), r, m) for (r, m), v in scores.items()))
    for s, r, m in table:
        print(f"reserve={r} margin={m:.2f}  mean objective={s:.4f}")
    best = table[0]
    print(f"BEST: reserve={best[1]} margin={best[2]}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"best": {"reserve": best[1], "margin": best[2], "objective": best[0]},
                   "grid": [{"reserve": r, "margin": m, "objective": s} for s, r, m in table]}, f, indent=1)


if __name__ == "__main__":
    main()
