"""
train_afterstate.py
===================
Trains the Afterstate-PI agent with domain randomization.

    python train_afterstate.py --seeds 0 1 2 --episodes 150 --procs 3

Protocol (all fixed before any evaluation-suite run of this agent):
  * Training scenarios are sampled from a randomized generator (load,
    topology with 2-5 edges, failures, link degradation, bursts, AI-mix
    shift). Training seeds: 10_000 + 1000*agent_seed + episode.
  * Model selection: after every `val_every` episodes the greedy policy is
    scored on a FIXED validation set (validation seeds 20_000+, same
    generator, never the evaluation suite); the best checkpoint is kept.
  * Policy iteration: the first `warm` episodes follow the base policy
    (tuned Reservation-EFT) to evaluate it, then epsilon-greedy improvement
    on the learned values (margin 0 during training).
  * Conservative-improvement margin: after training, the best checkpoint is
    scored on the validation set for each margin in MARGINS and the best
    margin is stored with the model. The evaluation suite is never touched.
"""

import argparse
import dataclasses
import json
import os
import random
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


def sample_training_scenario(rng: random.Random, sim_time_ms=8000.0):
    sys.path.insert(0, ROOT)
    from config import (DEFAULT_SIM_CONFIG, NODE_SPECS, BurstConfig, NodeSpec, NodeType,
                        scaled_config)
    load = rng.uniform(0.5, 2.2)
    n_edges = rng.choice([2, 3, 4, 5])
    topo = {}
    for i in range(n_edges):
        topo[f"edge_{i + 1}"] = NodeSpec(NodeType.EDGE_SERVER, freq_ghz=rng.uniform(2.5, 4.5),
                                         cores=rng.choice([2, 4, 6]), bandwidth_mbps=rng.uniform(60, 120),
                                         prop_delay_ms=rng.uniform(3, 8), kappa=2e-11, tx_power_w=0.6)
    if rng.random() < 0.5:
        topo["cloud"] = NODE_SPECS["cloud"]
    else:
        topo["cloud"] = NodeSpec(NodeType.CLOUD_SERVER, freq_ghz=rng.uniform(12, 20),
                                 cores=rng.choice([12, 16, 24]), bandwidth_mbps=rng.uniform(30, 70),
                                 prop_delay_ms=rng.uniform(25, 60), kappa=1e-11, tx_power_w=0.8)
    # load is relative to the default 2-edge network; scale with edge count so
    # bigger topologies are not trivially underloaded
    load_eff = load * (n_edges / 2.0) ** 0.5
    cfg = scaled_config(DEFAULT_SIM_CONFIG, load_eff)
    kw = dict(sim_time_ms=sim_time_ms, drain_ms=2000.0, topology=topo)
    if rng.random() < 0.3:
        kw["burst"] = BurstConfig(burst_multiplier=rng.uniform(2.0, 4.0),
                                  mean_normal_ms=rng.uniform(2000, 6000), mean_burst_ms=rng.uniform(300, 800))
    if rng.random() < 0.3:
        kw["ai_task_arrival_rate"] = cfg.ai_task_arrival_rate * rng.uniform(1.5, 3.0)
    cfg = dataclasses.replace(cfg, **kw)

    disruptions, links = [], []
    if rng.random() < 0.35:
        start = rng.uniform(0.2, 0.6) * sim_time_ms
        end = start + rng.uniform(1500, 4000)
        k = rng.choice([1, 1, 2])
        for name in rng.sample([f"edge_{i + 1}" for i in range(n_edges)], min(k, n_edges)):
            cores = topo[name].cores
            disruptions.append((name, start, end, rng.randint(1, max(1, cores - 1))))
    if rng.random() < 0.2:
        start = rng.uniform(0.2, 0.6) * sim_time_ms
        links.append(("cloud", start, start + rng.uniform(1500, 4000), rng.uniform(0.2, 0.6), rng.uniform(20, 100)))
    return cfg, disruptions, links


def episode_objective(sim, cfg=None):
    """Mean realized cost per ARRIVED task; unfinished tasks cost MISS_W
    (metrics.objective -- the same function every evaluated policy uses)."""
    from metrics import objective
    return objective(sim)


MARGINS = [0.0, 0.01, 0.03, 0.1, 0.3]
BASE_RESERVE, BASE_MARGIN = 3, 0.85   # tuned by tune_baselines.py


def make_base(cfg):
    from baselines_v2 import ReservationEFT
    return ReservationEFT(cfg, reserve=BASE_RESERVE, margin=BASE_MARGIN)


def evaluate_greedy(net, val_scenarios, margin=0.0):
    from afterstate_agent import AfterstateAgent
    from simulator import NetworkSimulator
    scores = []
    for seed, (cfg, dis, links) in val_scenarios:
        agent = AfterstateAgent(cfg, net=net, training=False, base=make_base(cfg), margin=margin)
        sim = NetworkSimulator(agent, cfg, seed=seed, disruptions=dis, link_events=links)
        sim.run()
        scores.append(episode_objective(sim, cfg))
    return sum(scores) / len(scores)


def train_one(args):
    agent_seed, episodes, warm, val_every, out_dir, n_val = args
    sys.path.insert(0, ROOT)
    import numpy as np
    from afterstate_agent import AfterstateAgent
    from baselines_v2 import PriorityAwareOracle
    from simulator import NetworkSimulator

    val_rng = random.Random(777)
    val_scenarios = [(20_000 + i, sample_training_scenario(val_rng)) for i in range(n_val)]

    # reference: behaviour policy's validation score (what policy iteration must beat)
    from metrics import full_summary  # noqa: F401  (import check)
    def val_score(make):
        sc = []
        for seed, (cfg, dis, links) in val_scenarios:
            sim = NetworkSimulator(make(cfg), cfg, seed=seed, disruptions=dis, link_events=links)
            sim.run()
            sc.append(episode_objective(sim, cfg))
        return sum(sc) / len(sc)
    ref_pa = val_score(lambda c: PriorityAwareOracle(c))
    ref = val_score(make_base)

    rng = random.Random(10_000 + 1000 * agent_seed)
    agent = AfterstateAgent(None, training=True, rng=random.Random(agent_seed),
                            np_rng=np.random.default_rng(agent_seed))
    log = {"agent_seed": agent_seed, "ref_pa_oracle_val": ref_pa, "ref_base_val": ref,
           "episodes": [], "val": []}
    best, best_ep = float("inf"), -1
    best_path = os.path.join(out_dir, f"afterstate_seed{agent_seed}.npz")
    t0 = time.time()
    for ep in range(episodes):
        cfg, dis, links = sample_training_scenario(rng)
        agent.cfg = cfg
        agent.base = make_base(cfg)
        agent.warm = ep < warm
        agent.margin = 0.0
        frac = ep / max(1, episodes - 1)
        agent.epsilon = 0.10 * (1 - frac) + 0.02 * frac
        sim = NetworkSimulator(agent, cfg, seed=10_000 + 1000 * agent_seed + ep,
                               disruptions=dis, link_events=links)
        sim.run()
        obj = episode_objective(sim, cfg)
        log["episodes"].append({"ep": ep, "objective": obj, "updates": agent.updates,
                                "loss": agent.losses[-1] if agent.losses else None})
        if (ep + 1) % val_every == 0 and ep >= warm:
            v = evaluate_greedy(agent.net, val_scenarios)
            log["val"].append({"ep": ep, "val_objective": v})
            if v < best:
                best, best_ep = v, ep
                agent.save(best_path)
            print(f"[seed {agent_seed}] ep {ep:3d}  train_obj={obj:.4f}  val(m=0)={v:.4f}  "
                  f"(base {ref:.4f}, PA-oracle {ref_pa:.4f}, best {best:.4f}@{best_ep})  {time.time() - t0:.0f}s",
                  flush=True)
    # conservative-improvement margin selection on the validation set
    best_net = AfterstateAgent.load_net(best_path)
    margin_scores = {m: evaluate_greedy(best_net, val_scenarios, margin=m) for m in MARGINS}
    best_margin = min(margin_scores, key=margin_scores.get)
    print(f"[seed {agent_seed}] margin scores {margin_scores} -> margin {best_margin} "
          f"(base {ref:.4f})", flush=True)
    log.update(best_val=best, best_ep=best_ep, wall_s=time.time() - t0,
               margin_scores={str(k): v for k, v in margin_scores.items()}, best_margin=best_margin,
               best_margin_val=margin_scores[best_margin])
    with open(os.path.join(out_dir, f"afterstate_seed{agent_seed}_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    return agent_seed, margin_scores[best_margin], ref, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--warm", type=int, default=15)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(ROOT, "models"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(s, a.episodes, a.warm, a.val_every, a.out, a.n_val) for s in a.seeds]
    with Pool(min(a.procs, len(jobs))) as pool:
        for seed, best, ref, ep in pool.imap_unordered(train_one, jobs):
            print(f"== seed {seed}: validation objective {best:.4f} (checkpoint ep {ep}, tuned margin) vs "
                  f"base heuristic {ref:.4f}: {'BETTER' if best < ref else 'not better'}", flush=True)


if __name__ == "__main__":
    main()
