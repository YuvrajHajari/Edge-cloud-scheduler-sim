# When Does Learning Help Edge Offloading?

*A SimPy study of task offloading in a cloud-edge network: a priority-exact cost model, a core-reservation heuristic, and what evolution strategies find under compound stress.*

**Paper:** [`paper/main.pdf`](paper/main.pdf) (IEEE format, 13 pages). Every number in it maps to a result file in [`paper/VERIFICATION.md`](paper/VERIFICATION.md). Every claim is tracked in [`CLAIMS.md`](CLAIMS.md).

---

## The short version

A dispatcher sends each arriving task to one of two edge servers or the cloud. There are two kinds of task: latency-critical **microservices** (30–90 ms deadlines) and compute-heavy **AI tasks** (400–1,000 ms deadlines). Each server runs a **non-preemptive priority queue**, in which a waiting microservice overtakes any waiting AI task but never interrupts a running one.

1. **The original cost model was wrong.** The first version of this project predicted waits as if each server were a first-in, first-out queue. At twice the nominal load, that model mispredicts microservice waits by **2,474 ms** on average. An exact replay of the real priority discipline is off by **0.82 ms**.
2. **The "oracle" was not a ceiling.** A myopic oracle that trusts the wrong model misses **80.18%** of microservice deadlines at 2× load. With the exact model it misses **23.62%**. A core-reservation heuristic (**Reservation-EFT**) misses **0.00%**.
3. **Learning helps narrowly.** A 20-parameter linear rule trained with evolution strategies (ES), starting from Reservation-EFT, gives these results:
   - **Wins:** 2.1–7.6% lower cost in 8 of 9 run-scenario pairs, at 2× load, with an AI-heavy mix, and on an unseen six-edge topology.
   - **Losses:** up to 9.5% higher cost elsewhere, and worse in 16 of 33 run-scenario pairs.
   - **Compound stress:** about 10% lower cost in 2 of 3 training runs.
4. **What learning found can be written by hand.** One "microservice backlog per core" term, read off the learned weights and added to Reservation-EFT, reproduces the compound-stress gain:
   - **On the evaluation seeds:** −10.7% cost.
   - **On 20 fresh seeds:** −9.5% cost.
   - **Elsewhere:** at most 1.5% worse.

   This ablation was designed after seeing the results and is labelled post-hoc throughout.

### Selected results (mean over 20 evaluation seeds; lower cost is better)

| Policy | S01 nominal cost | S03 2× load: cost / micro-miss | S11 compound: cost / micro-miss |
|---|---|---|---|
| Myopic oracle, legacy FIFO model | 0.181 | 3.002 / 80.18% | 1.928 / 48.30% |
| Myopic oracle, priority-aware model | 0.181 | 1.144 / 23.62% | 0.701 / 15.50% |
| Tabular Q-learning (legacy) | 0.181 | 1.768 / 50.26% | 1.137 / 33.37% |
| Deep Q-network (legacy) | 0.181 | 4.633 / 83.55% | 6.988 / 74.48% |
| Type-aware static rule | 0.185 | 0.662 / 0.00% | 0.861 / 9.33% |
| **Reservation-EFT** (strong heuristic) | **0.181** | 0.644 / 0.00% | 0.419 / 2.31% |
| ES-trained linear rule (run 1) | 0.184 | **0.625** / 0.01% | **0.373** / 0.24% |
| Reservation-EFT + backlog term (post-hoc) | 0.183 | 0.645 / 0.00% | 0.374 / **0.17%** |

The full 14-policy × 11-scenario tables with 95% bootstrap intervals are in [`results/v2/tables.md`](results/v2/tables.md) and in the paper.

---

## What changed from the first version

The first version of this README claimed the following. The v2 evaluation does not support these claims:

| Old claim | What v2 shows |
|---|---|
| The oracle is a "theoretical ceiling" | It is myopic and used a wrong cost model. A zero-queueing lower bound replaces it as the floor. |
| The RL agents tie the best possible scheduler | They tie only at nominal load. Under overload and bursts they collapse, because their reward was the wrong cost model. |
| The batch-window oracle fixes overload (about 5% misses) | It is best in one scenario (S09) but 50–118% worse than Reservation-EFT in S08 and S11. |
| The RL agents adapt to server failures | Against Reservation-EFT they lose every failure scenario (S04, S05, S11). |
| Curriculum training closes the gap | Not re-evaluated in v2. Treat this as unverified. |

The v2 engine still reproduces the legacy results bit for bit. Golden per-task fingerprints cover round-robin, the type-aware rule, the FIFO oracle and Q-learning. The old numbers were computed correctly; it is their interpretation that changed.

---

## Getting started

```bash
pip install -r requirements.txt
```

The repository tracks some compiled `__pycache__` files from the original commit history, so run Python with `PYTHONDONTWRITEBYTECODE=1` (or `python -B`) to keep the working tree clean.

```bash
# Tests: legacy bit-exactness, queueing theory (Pollaczek-Khinchine, Cobham),
# predictor exactness, objective monotonicity
python -m pytest -q tests

# Full evaluation: 14 policies x 11 scenarios x 20 seeds (about 15 min on 10 processes)
python run_suite.py --all --procs 10 --out results/v2/final.csv
python analyze.py results/v2/final.csv --ref reservation_eft --out results/v2/tables.md
python make_figures.py --suite results/v2/final.csv --out figures/

# Supporting experiments
python experiment_predictor_accuracy.py
python experiment_queueing_validation.py
python compute_lower_bound.py
python tune_baselines.py --procs 10                  # Reservation-EFT knobs, training scenarios only
python train_es.py --runs 0 1 2 --generations 20 --procs 9

# Post-hoc backlog ablation and S11 fresh-seed replication
python tune_backlog.py --procs 10
python run_suite.py --policies reservation_eft_backlog --procs 10 --out results/v2/ablation_backlog.csv

# Paper tables and figures (regenerated from the result files)
python paper/make_tables.py
python paper/make_ablation_tables.py
python paper/make_arch_fig.py
python paper/diagnose_s11.py
```

To build the paper, upload `paper/` to Overleaf, or run `tectonic -X compile main.tex` inside `paper/`.

---

## Project structure

```
├── config.py, task.py, node.py, generator.py, simulator.py, metrics.py
│                                # SimPy engine: topologies, MMPP bursts, failures,
│                                # link degradation, drain period, realized-cost objective
├── predictor.py                 # exact priority-aware start-time replay (fast + reference)
├── baselines_v2.py              # priority-aware oracle, Reservation-EFT, backlog variant
├── learned_rule.py, train_es.py # ES-trained linear dispatching rule
├── afterstate_agent.py, train_afterstate.py   # value-based ablation (did not work)
├── scenarios.py                 # 11-scenario evaluation suite, seeds 1000-1019
├── policies.py                  # registry: policy name -> code
├── run_suite.py, analyze.py, make_figures.py  # evaluation, statistics, figures
├── tune_baselines.py, tune_backlog.py         # tuning on training scenarios only
├── experiment_*.py, compute_lower_bound.py    # supporting experiments
├── schedulers.py, oracle_*.py, q_learning_scheduler.py, dqn_scheduler.py,
│   gated_controller.py, mlp.py, train_q_learning*.py, train_dqn.py, main.py
│                                # original (v1) policies and scripts, unchanged in behaviour
├── tests/                       # legacy fingerprints, queueing theory, predictor, metrics
├── results/v2/                  # every result file the paper uses
├── models/                      # trained ES weights and logs
├── figures/                     # generated figures
├── paper/                       # IEEE paper, bibliography, table scripts, receipts
└── CLAIMS.md                    # claim ledger with sources and corrections
```

---

## Known limitations

- **Synthetic workload:** uniform task distributions and Poisson or MMPP arrivals, not traces.
- **One simulator:** the queueing tests validate the engine, not the parameters of any real deployment.
- **Exact predictions:** every rule assumes exact task sizes at dispatch. Real systems only estimate them, and this is the main open question.
- **Held-out scope:** only the six-edge topology (S09) lies outside the training ranges.
- **Post-hoc ablation:** the backlog ablation came after the results were seen. Its weight was tuned on training scenarios, and its compound-stress result held on fresh seeds.
- **Statistics:** there is no correction for multiple comparisons, and 20 seeds per cell.

---

## Author

Yuvraj Singh Hajari, Department of Computer Science and Engineering, Vellore Institute of Technology, Chennai.

An AI assistant (Claude, Anthropic) helped write simulation and analysis code and draft parts of the paper. This is also disclosed in the paper's acknowledgment.
