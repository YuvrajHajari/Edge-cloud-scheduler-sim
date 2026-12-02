"""
train_es.py
===========
Optimises learned_rule.LearnedRule's weights with Evolution Strategies
(Salimans et al., 2017): antithetic Gaussian perturbations, rank-based
fitness shaping, common random numbers (every population member is scored
on the SAME sampled training scenarios each generation), Adam on the ES
gradient estimate.

    python train_es.py --runs 0 1 2 --generations 30 --procs 9

Protocol (fixed before any evaluation-suite run of this policy):
  * Training scenarios: train_afterstate.sample_training_scenario, seeds
    50_000 + 1000*run + 10*generation + k.
  * Model selection: every `val_every` generations the current mean weights
    are scored on the fixed validation set (seeds 20_000+, same generator as
    afterstate training, never the evaluation suite); best kept.
"""

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _eval(args):
    theta, seed, kind = args
    sys.path.insert(0, ROOT)
    from train_afterstate import sample_training_scenario, make_base
    from learned_rule import LearnedRule
    from simulator import NetworkSimulator
    from metrics import objective
    rng = random.Random(seed)
    cfg, dis, links = sample_training_scenario(rng)
    sched = make_base(cfg) if kind == "base" else LearnedRule(cfg, theta)
    sim = NetworkSimulator(sched, cfg, seed=seed, disruptions=dis, link_events=links)
    sim.run()
    return objective(sim)


def val_seeds(n):
    # identical construction to train_afterstate's validation set
    rng = random.Random(777)
    sys.path.insert(0, ROOT)
    from train_afterstate import sample_training_scenario
    out = []
    for i in range(n):
        st = rng.getstate()
        sample_training_scenario(rng)
        out.append((20_000 + i, st))
    return out


def _eval_val(args):
    theta, seed, rng_state, kind = args
    sys.path.insert(0, ROOT)
    from train_afterstate import sample_training_scenario, make_base
    from learned_rule import LearnedRule
    from simulator import NetworkSimulator
    from metrics import objective
    rng = random.Random()
    rng.setstate(rng_state)
    cfg, dis, links = sample_training_scenario(rng)
    sched = make_base(cfg) if kind == "base" else LearnedRule(cfg, theta)
    sim = NetworkSimulator(sched, cfg, seed=seed, disruptions=dis, link_events=links)
    sim.run()
    return objective(sim)


def main():
    sys.path.insert(0, ROOT)
    from learned_rule import THETA_HEUR, THETA_NAIVE, FEATURES
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, nargs="+", default=[0])
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--pairs", type=int, default=8, help="antithetic pairs per generation")
    ap.add_argument("--scenarios", type=int, default=6, help="training scenarios per generation")
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--init", choices=["heur", "naive"], default="heur")
    ap.add_argument("--out", default=os.path.join(ROOT, "models"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vs = val_seeds(a.n_val)

    with Pool(a.procs) as pool:
        base_val = float(np.mean(pool.map(_eval_val, [(None, s, st, "base") for s, st in vs])))
        print(f"base (Reservation-EFT) validation objective: {base_val:.4f}", flush=True)
        for run in a.runs:
            rs = np.random.default_rng(run)
            theta = (THETA_HEUR if a.init == "heur" else THETA_NAIVE).copy()
            D = len(theta)
            m, v = np.zeros(D), np.zeros(D)
            log = {"run": run, "init": a.init, "base_val": base_val, "gens": [], "val": []}
            best_val, best_theta, best_gen = float("inf"), theta.copy(), -1
            t0 = time.time()
            for g in range(a.generations + 1):
                if g % a.val_every == 0:
                    vv = float(np.mean(pool.map(_eval_val, [(theta, s, st, "rule") for s, st in vs])))
                    log["val"].append({"gen": g, "val_objective": vv, "theta": theta.tolist()})
                    if vv < best_val:
                        best_val, best_theta, best_gen = vv, theta.copy(), g
                    print(f"[run {run}] gen {g:2d}  val={vv:.4f}  (base {base_val:.4f}, best {best_val:.4f}@{best_gen})"
                          f"  {time.time() - t0:.0f}s", flush=True)
                if g == a.generations:
                    break
                eps = rs.standard_normal((a.pairs, D))
                seeds = [50_000 + 1000 * run + 10 * g + k for k in range(a.scenarios)]
                jobs = []
                for i in range(a.pairs):
                    for sign in (+1, -1):
                        th = theta + sign * a.sigma * eps[i]
                        jobs += [(th, s, "rule") for s in seeds]
                res = np.array(pool.map(_eval, jobs)).reshape(a.pairs, 2, a.scenarios).mean(axis=2)
                # rank-based fitness shaping over all 2*pairs members (lower objective = better)
                flat = res.reshape(-1)
                ranks = np.empty_like(flat)
                ranks[np.argsort(flat)] = np.arange(len(flat))
                util = (ranks / (len(flat) - 1) - 0.5).reshape(a.pairs, 2)   # high = bad
                grad = ((util[:, 0] - util[:, 1])[:, None] * eps).sum(axis=0) / (2 * a.pairs * a.sigma)
                # Adam descent (we minimise the objective)
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad ** 2
                mh, vh = m / (1 - 0.9 ** (g + 1)), v / (1 - 0.999 ** (g + 1))
                theta = theta - a.lr * mh / (np.sqrt(vh) + 1e-8)
                log["gens"].append({"gen": g, "pop_mean_obj": float(flat.mean()), "pop_best_obj": float(flat.min())})
            log.update(best_val=best_val, best_gen=best_gen, best_theta=best_theta.tolist(),
                       features=FEATURES, wall_s=time.time() - t0)
            tag = f"es_rule_{a.init}_run{run}"
            np.save(os.path.join(a.out, f"{tag}.npy"), best_theta)
            with open(os.path.join(a.out, f"{tag}_log.json"), "w") as f:
                json.dump(log, f, indent=1)
            print(f"== run {run}: best validation {best_val:.4f} at gen {best_gen} vs base {base_val:.4f}: "
                  f"{'BETTER' if best_val < base_val else 'not better'}", flush=True)


if __name__ == "__main__":
    main()
