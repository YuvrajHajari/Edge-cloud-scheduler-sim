"""
run_suite.py
============
Runs policies x pre-registered scenarios x evaluation seeds in parallel and
writes one CSV row per run (metrics.FullSummary fields + identifiers).

    python run_suite.py --policies type_aware oracle_myopic_fifo --out results/baselines.csv
    python run_suite.py --all --procs 10 --out results/all.csv

Each run is fully determined by (policy, scenario, seed), so rows are
reproducible individually and the CSV is the single source for every
table and figure.
"""

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))


def _job(args):
    policy, scenario_name, seed, extra_modules = args
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import importlib
    for m in extra_modules:           # modules that register extra policies
        importlib.import_module(m)
    from scenarios import SUITE_BY_NAME
    from simulator import NetworkSimulator
    from metrics import full_summary
    import policies

    sc = SUITE_BY_NAME[scenario_name]
    t0 = time.time()
    sched = policies.make(policy, sc.cfg)
    sim = NetworkSimulator(sched, seed=seed, **sc.sim_kwargs())
    sim.run()
    row = full_summary(policy, sim).as_dict()
    row.update(policy=policy, scenario=scenario_name, seed=seed, wall_s=round(time.time() - t0, 2))
    return row


def main():
    sys.path.insert(0, ROOT)
    from scenarios import SUITE, EVAL_SEEDS
    import policies

    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*", default=[])
    ap.add_argument("--all", action="store_true", help="every registered policy")
    ap.add_argument("--scenarios", nargs="*", default=[s.name for s in SUITE])
    ap.add_argument("--seeds", type=int, default=len(EVAL_SEEDS), help="use the first N eval seeds")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--extra-modules", nargs="*", default=[],
                    help="modules to import that register additional policies")
    ap.add_argument("--seed-list", nargs="*", type=int, default=None,
                    help="explicit seeds instead of the eval seeds (e.g. a fresh replication set)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import importlib
    for m in a.extra_modules:
        importlib.import_module(m)
    names = list(policies.REGISTRY) if a.all else a.policies
    seeds = a.seed_list if a.seed_list else EVAL_SEEDS[:a.seeds]
    jobs = [(p, s, seed, tuple(a.extra_modules)) for p in names for s in a.scenarios
            for seed in seeds]
    print(f"{len(jobs)} runs: {len(names)} policies x {len(a.scenarios)} scenarios x {len(seeds)} seeds "
          f"on {a.procs} processes", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows, t0 = [], time.time()
    with Pool(a.procs) as pool:
        for i, row in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            rows.append(row)
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: (r["policy"], r["scenario"], r["seed"]))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
