# Paper receipts

This file is not part of the paper. It records where every number and reference in `main.tex` comes from, so that a co-author, reviewer or examiner can check any claim in one step.

## Build

```
python paper/make_arch_fig.py     # Fig. 1 (reads config.NODE_SPECS)
python paper/make_tables.py       # every results table, from the raw result files
python paper/diagnose_s11.py      # S11 miss-location diagnostic (Sec. VII-E)
python tune_backlog.py --procs 10 # post-hoc ablation: tune beta on training scenarios
python run_suite.py --policies reservation_eft_backlog --procs 10 --out results/v2/ablation_backlog.csv
python run_suite.py --policies reservation_eft reservation_eft_backlog es_rule_run0 es_rule_run1 es_rule_run2 \
    --scenarios S11_compound --seed-list 2000 2001 ... 2019 --procs 10 --out results/v2/s11_fresh_seeds.csv
python paper/make_ablation_tables.py   # Table IX (post-hoc ablation)
cd paper && tectonic -X compile main.tex   # or upload paper/ to Overleaf (pdfLaTeX)
```

- Run the Python scripts with `PYTHONDONTWRITEBYTECODE=1 python -B`, because `__pycache__` is tracked in git.
- The remaining figures are copies of `figures/*.png`, produced by `make_figures.py --suite results/v2/final.csv`.

## Numbers → sources

| Claim in paper | Source |
|---|---|
| FIFO projection microservice error 179.31 / 951.84 / 2,474.18 ms; replay 0.17 / 0.73 / 0.82 ms; exact fraction 94.9 / 69.2 / 62.7%; AI 58.94 → 27.77 and 218.81 → 184.23 ms, 28.3% exact | `results/v2/predictor_accuracy.csv` (CLAIMS C3) → `tables/tab_predictor.tex` |
| P–K −0.50%, Cobham −0.90% / +0.78%; ρ 0.60 / 0.70; 300 s horizon, 20 s warm-up, 3 seeds; tolerances 5% / 8% | `results/v2/queueing_validation.csv`, `tests/test_queueing_theory.py` (C2) |
| Microservice misses at 2×: 80.18 / 23.62 / 0.00%; S08 83.28 / 25.73 / 0.00; S06 29.01 / 17.33 / 0.00; S11 48.30 / 15.50 / 2.31 | `results/v2/final.csv`, `miss_rate_micro` (C6), `tables/mechanism_s03.json` |
| All objective means, best-per-row | `results/v2/final.csv` → `tables/tab_objective.tex` |
| Paired differences, W/T/L tallies (ES0 2/3/6, ES1 4/2/5, ES2 4/2/5, BW 1/1/9), "8 of 9 pairs 2.1–7.6%", "16 of 33 pairs, up to 9.5%" | `final.csv` + `analyze.bootstrap_ci` (n = 20,000, seed 0, 1% band) → `tables/tab_paired.tex`, `tables/tally.json`; identical to `results/v2/tables.md` (C11) |
| Miss rates, AI latency, p99, LB in S03/S08/S09/S11 | `final.csv`, `results/v2/lower_bound.csv` → `tables/tab_miss.tex` (C13) |
| S11 diagnostic (seeds 1000–1005). Misses: REFT 4,081, of which 4,064 in the window and 2,642 on edge_2; ES1 388, of which 284 on the cloud and 83 on edge_2. Microservices dispatched in the window (edge_1 / edge_2 / cloud): REFT 8,961 / 17,259 / 1,817; ES1 3,172 / 21,666 / 3,199. AI tasks to edge_2: 9 / 16 | `paper/diagnose_s11.py` → `tables/s11_diagnostic.json` |
| ES validation: init 0.4002, best 0.3918 / 0.3912 / 0.3924 at gens 15 / 10 / 5, REFT 0.3876; wall 970 / 748 / 127,768 s | `models/es_rule_heur_run*_log.json` → `tables/es_meta.json` |
| Learned weights | `models/es_rule_heur_run*_log.json` (`best_theta`) → `tables/tab_weights.tex` |
| REFT tuning 0.4341 (R = 3, m = 0.85) vs 0.4361 (R = 1, m = 0.7) | `results/v2/tune_reservation_eft.json` (C8) |
| Afterstate 1.045 / 1.354 vs 0.413; first attempt 1.889 / 2.229 vs 0.690 | `results/v2/ablation_afterstate_pilot/pilot.log`, `first_attempt_single_step_td.log` (C9) |
| Naive ES 0.584 → 0.540 vs 0.388 | `results/v2/ablation_es_naive_init/es_pilot.log` (C10) |
| S01 REFT miss 2.29% vs LB 2.25%; AI 34.72% vs 34.10% | `final.csv`, `lower_bound.csv` |
| 3,080 runs, 895 s, 10 processes | `results/v2/final_run.log` |
| Median wall time per task: 96 / 193 / 233 µs | `final.csv` `wall_s / n_arrived`, median over runs |
| Energy 18.81 → 19.20 mJ (S03) | `final.csv` `mean_energy_mj` |
| Arrivals per run 10,636 (S01), 21,316 (2×) | `final.csv` `n_arrived` |
| Post-hoc backlog ablation: β grid, best 0.1 (−0.62% on 32 training scenarios); suite deltas, 1/7/3 tally; S11 −10.7% (18/20 seeds), misses 2.31 → 0.17% (micro) and 7.06 → 5.06% (overall); fresh seeds −9.5 / −9.5 / −9.2 / −0.5% with 14 / 14 / 13 / 9 seeds better; fresh micro misses 1.95 → 0.20% | `tune_backlog.py` → `results/v2/tune_reservation_eft_backlog.json`; `results/v2/ablation_backlog.csv`, `results/v2/s11_fresh_seeds.csv` → `paper/make_ablation_tables.py` → `tables/tab_ablation.tex`, `tables/ablation.json` |
| S11 per-seed: ES0 / ES1 / ES2 better than REFT on 11 / 17 / 16 of 20 seeds | `tables/ablation.json` (`s11_eval_per_seed`) |
| S03 microservice misses: ES0 / ES1 / ES2 at 0.020 / 0.012 / 0.023% vs REFT 0.00% | `final.csv` `miss_rate_micro` |
| S11 routing in the window, seeds 1000–1005 (microservices sent to edge_1 / microservice misses): REFT 8,961 / 4,081; ES0 7,460 / 3,028; backlog rule 5,574 / 355; ES1 3,172 / 388 | `paper/diagnose_s11.py` → `tables/s11_diagnostic.json` |
| β = 0 reproduces REFT exactly (S11, seed 1003: 0.2823047844742985 in both) | checked 2026-12-02 |
| Hardware and versions | i5-1235U, 12 threads, 16 GB; Python 3.13.4, SimPy 4.1.2, NumPy 2.5.5, Matplotlib 3.11.2 (checked in the venv on 2026-12-02) |
| 16 tests pass | `pytest tests` (2026-12-02) |
| Model parameters, ES hyperparameters, generator ranges, baselines | `config.py`, `task.py`, `metrics.py`, `train_es.py`, `train_afterstate.py`, `learned_rule.py`, `baselines_v2.py`, `oracle_upgrades.py`, `q_learning_scheduler.py`, `dqn_scheduler.py`, `gated_controller.py`, `scenarios.py` |
| Corrected objective disclosure | `metrics.unfinished_cost`, `tests/test_metrics.py`, `results/v2/final_v0_flawed_objective.csv` (C12) |

## References → verification

Every entry in `refs.bib` was checked on 2026-12-02. Entries with a DOI were checked against the Crossref registry (`api.crossref.org/works/<DOI>`). The others were checked on the publisher or proceedings page:

- **JMLR:** wierstra2014nes, patterson2024empirical.
- **NeurIPS proceedings:** mania2018ars, agarwal2021precipice. No pages are given for agarwal2021precipice because the page range could not be confirmed.
- **ICLR 2015:** kingma2015adam. It is a peer-reviewed conference paper. Note that ICLR 2015 has no formal proceedings volume beyond OpenReview and arXiv; drop this entry if the venue's rules exclude it.
- **Books:** Sutton & Barto, MIT Press 2018; Kleinrock, Wiley 1975; Harchol-Balter, CUP 2013; Efron & Tibshirani, Chapman & Hall 1993.

No arXiv-only preprint is cited. Salimans et al. (2017), which the code docstring of `train_es.py` mentions, is arXiv-only and is deliberately not cited.

## Independent audit (2026-12-02)

A separate model (Claude Sonnet) audited the draft from the raw files: it recomputed every number, checked the code and config claims, queried Crossref for all 37 DOIs, and checked the non-DOI references on the publisher pages. It edited nothing.

**Confirmed:**
- Every table cell and every tally.
- All 37 DOIs (title, authors, venue, volume, issue, pages, year).
- 16/16 tests pass.
- The S11 diagnostic reproduces exactly.

**Found and fixed in the paper:**
- ES wall time per task: 234 → 233 µs.
- Heatmap caption: 14 → 10 policies.
- "A thousand times per second" → about 70 AI placements per second.
- The batch-window oracle "loses everything else" → it ties S03.
- "At or below 0.02%" → "never exceeds 0.023%".
- Q-learning ε: annealed from 0.35 to 0.02, not a fixed 0.2.
- Fingerprints: 6 cases covering 4 policies, not 9 policies. CLAIMS.md C1 was corrected too.
- Predictor test: states 20,160 checks, with a test threshold of 15,000 and a 1e-9 tolerance.
- S10 lies inside the training ranges; only S09 is outside the training support.
- The legacy learners cannot use S09's extra edges.
- "Each policy run on the suite exactly once" was false. The real history is now disclosed: preliminary heuristic runs on the suite, then two full runs.
- "Every result uses the corrected objective" → only the evaluation-suite results do. Tuning, validation and the ablations use the old objective.
- S11 mechanism: "spreads traffic" was unsupported. The paper now reports the dispatch counts and says the edge_2 effect is unexplained.
- Afterstate failure: the paper now states the pilot budget (30 and 20 episodes) and the margin-grid edge case.
- "Every legacy learner collapses": Q-learning in S08 is now named as the exception.
- "Within 0.04 points in calm conditions" → "at nominal load".
- The predictor error trend is confounded with the trajectory policy; this is now stated.
- The mechanism figure scope: seven stress scenarios.
- Zhang et al.: "known channel" was inaccurate, since the channel is stochastic.
- Tang and Wong description: reworded to the verified wording.
- "Pre-registered" → "fixed before the learned policies were designed, recorded by repository timestamps".
- The learning-curve figure no longer references the internal ID "C12".

**Second audit (2026-12-02, after the post-hoc backlog ablation and the review-driven revision).**

Claude Sonnet recomputed every new number from the raw CSVs. It also re-ran the β tuning and spot-checked suite runs; all reproduced exactly. β = 0 was bit-identical to REFT on all 32 tuning scenarios, and the tests passed 16/16.

Fixed after this audit:
- **"Elsewhere … one win" → "the other ten scenarios: no wins".** The single win is S11 itself.
- **Causal wording → sufficiency wording,** in the abstract, conclusion and §VII-G.
- **"The decomposition is clean" removed.**
- **"Selection on the first seed set" → ordinary variation between seed sets.** Both ES runs shrink similarly on the fresh seeds.
- **"A term we had not written" → a feature included but unused in the heuristic.**
- **The S05 tie is flagged as a knife edge** (+0.998%).
- **ES run 0 added to Table IX.** Routing diagnostics added for the backlog rule and ES0, which explains why ES0 has the weight but not the gain.
- **The tuning seeds are described exactly.** The 32 tuning scenarios include the 16 used to tune REFT.

**Not independently verified by the auditor:** the Mania pages (1800–1809 from the NeurIPS metadata), the Henderson pages (3207–3214 from Scopus, as seen in our search), and the book entries. These were checked in our own searches; see above.
