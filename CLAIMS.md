# Claim ledger

Every quantitative claim in the paper/README, the script that produces it, and the file it lands in.
A claim not in this table should not appear in the paper. Status: ✅ verified from the file listed,
⏳ pending final run.

| # | Claim | Produced by | Evidence file | Status |
|---|---|---|---|---|
| C1 | **(corrected 2026-12-02 after the paper audit)** The v2 engine reproduces legacy results bit-for-bit on 6 golden per-task fingerprint cases covering 4 legacy policies: round-robin, type-aware, FIFO oracle and Q-learning. The cases cover 1×/2× load, a disruption and online Q-learning training. DQN, random, greedy, batch-window and gated are not fingerprinted. | `tests/test_legacy_regression.py` (golden hashes captured from commit 5177d03) | test output | ✅ |
| C2 | Simulator matches closed-form queueing theory: P-K M/G/1 −0.50%, Cobham priority class 0 −0.90%, class 1 +0.78% | `experiment_queueing_validation.py` (asserted in `tests/test_queueing_theory.py`) | `results/v2/queueing_validation.csv` | ✅ |
| C3 | Legacy FIFO cost model mispredicts microservice waits by 179 ms (1×), 952 ms (1.5×), 2,474 ms (2×); priority-aware replay 0.17 / 0.73 / 0.82 ms | `experiment_predictor_accuracy.py` (3 seeds) | `results/v2/predictor_accuracy.csv` | ✅ |
| C4 | Fast two-pointer predictor is exactly equal to the full reference replay | `tests/test_predictor.py::test_fast_equals_reference_on_real_states` (20k+ real states) | test output | ✅ |
| C5 | **(corrected after independent review)** The type-aware rule beats or ties the legacy *learned* policies (Q-learning, DQN, gated) on overall miss rate in all 11 scenarios. It does NOT beat every legacy model-based policy: the batch-window oracle is slightly better on S09 (6.21% vs 6.37%), and the FIFO oracle is negligibly better on S04 (2.289% vs 2.294%). | `run_suite.py --all` → `analyze.py` | `results/v2/final.csv` | ✅ (as corrected) |
| C6 | Oracle collapse decomposes: micro miss at 2× = 80.2% (FIFO model) → 23.6% (priority-aware model) → 0.0% (+ core reservation) | `run_suite.py` | `results/v2/final.csv` (S03, `miss_rate_micro`: 80.18 / 23.62 / 0.00%) | ✅ (independently recomputed) |
| C7 | ~34% of AI tasks miss even with zero queueing (nominal); bound is capacity-agnostic, hence loose under overload | `compute_lower_bound.py` | `results/v2/lower_bound.csv` | ✅ |
| C8 | Reservation-EFT knobs tuned on training scenarios only: reserve=3, margin=0.85 | `tune_baselines.py` | `results/v2/tune_reservation_eft.json` | ✅ |
| C9 | Value-based afterstate policy iteration fails to match the base heuristic (validation 1.04–1.35 vs 0.41) | `train_afterstate.py` (pilot) | `results/v2/ablation_afterstate_pilot/` | ✅ |
| C10 | ES from naive init improves (0.584 → 0.540) but stays far from the heuristic (0.388) in 10 generations | `train_es.py --init naive` (pilot) | `results/v2/ablation_es_naive_init/` | ✅ |
| C11 | **ES rule vs Reservation-EFT (seed-paired, 95% CI, ±1% equivalence band):** better in S03 (−1.0/−2.9/−2.3%), S08 (−2.1/−2.8/−2.6%) and S09 (−3.0/−7.6/−6.6%) for all 3 runs. In S11 runs 1 and 2 are better by −10.9/−10.1%, while run 0 is a tie (−1.9%, CI includes 0). Worse by +0.6 to +3.8% in the easy/nominal scenarios (run 1 +9.5% in S05). On its own *training-distribution validation set*, ES is NOT better than the heuristic (0.391–0.392 vs 0.388). The batch-window oracle, not ES, is best on S09 (0.519 vs 0.577). | `train_es.py --init heur` → `run_suite.py` → `analyze.py` | `results/v2/final.csv`, `results/v2/tables.md`, `results/v2/train_es_heur.log` | ✅ (independently recomputed) |
| C13 | **What drives the ES gains.** In S03/S08/S09 overall miss rates barely change (e.g. S03 6.27% → 6.24%); the objective gain comes from AI tasks that miss anyway finishing less late (S03 mean AI latency 3,732 → 3,575 ms vs 400–1,000 ms deadlines). The genuine deadline improvement is S11: microservice misses 2.31% → 0.24/0.29% (runs 1/2), overall 7.06% → 5.12/5.22%. | `results/v2/final.csv` | same | ✅ |
| C12 | **Correction (disclosed):** the first final run used an objective that charged unfinished tasks only `MISS_W`, making a never-finished late task cheaper than one finished late (non-monotone). Fixed by charging `MISS_W` + latency term at censored latency (`metrics.unfinished_cost`, pinned by `tests/test_metrics.py`). Miss-rate metrics were unaffected. ES/afterstate were *trained* with the old objective; all *evaluation* uses the corrected one. The flawed run is kept for transparency. | `metrics.py`, `tests/test_metrics.py` | `results/v2/final_v0_flawed_objective.csv` (superseded) | ✅ |

| C14 | **POST-HOC (2026-12-02).** One hand-written backlog term added to Reservation-EFT's microservice rule: score = predicted latency / deadline + β·(pending microservices + 1)/available cores. β = 0.1 was tuned on 32 training scenarios (seeds 30,000+, corrected objective). Results: S11 −10.7% (18 of 20 seeds better), microservice misses 2.31% → 0.17%. Suite tally 1/7/3, worst loss +1.5%. No gain in S03/S08/S09. S11 on fresh seeds 2000–2019: backlog −9.5%, ES1 −9.5%, ES2 −9.2%, ES0 −0.5% (tie). | `tune_backlog.py`, `run_suite.py --seed-list`, `paper/make_ablation_tables.py` | `results/v2/tune_reservation_eft_backlog.json`, `results/v2/ablation_backlog.csv`, `results/v2/s11_fresh_seeds.csv`, `paper/tables/ablation.json` | ✅ (independently recomputed 2026-12-02; the test shows sufficiency, not necessity) |

## Protocol guarantees

- Scenario suite (`scenarios.py`) was written before any v2 learned policy was designed or trained.
- Evaluation seeds 1000–1019 are disjoint from all training (42–241 legacy; 10 000+ afterstate; 50 000+ ES),
  tuning (30 000+) and validation (20 000+) seeds.
- Model/margin/checkpoint selection uses the validation set only; the evaluation suite is run once per final policy.
- Unfinished tasks are counted as deadline misses (`drain_ms` = 5 s > max deadline makes this exact).

## Known limitations (stated, not hidden)

- "Held-out" applies strictly to the S09/S10 topologies. The training generator's load, AI-mix, burst and failure
  ranges cover S03, S08, S11 and the load part of S09.
- Training/validation episodes use 8 s + 2 s drain; evaluation uses 20 s + 5 s drain.
- ES checkpoint selection used 12 validation scenarios.
- There is no multiple-comparison correction across the 11 × 13 comparison cells. With n = 20 seeds, percentile
  bootstrap CIs are somewhat anti-conservative.
- `results/v2/train_es_heur.log`, run 2, generation 20, reports 127,768 s of wall time. The machine was suspended
  overnight; computation was unaffected.
- All verdicts above were independently recomputed from the raw CSVs by a second model (2026-11-29).
