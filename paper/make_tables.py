"""Generates every results table in the paper directly from the result files,
so no number is transcribed by hand.

    python paper/make_tables.py   ->  paper/tables/*.tex

Sources: results/v2/final.csv, predictor_accuracy.csv, queueing_validation.csv,
lower_bound.csv, models/es_rule_heur_run*_log.json. The paired bootstrap uses
analyze.bootstrap_ci with the same settings as results/v2/tables.md
(20,000 resamples, seed 0), so the two agree exactly.
"""
import csv
import json
import os
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from analyze import bootstrap_ci  # noqa: E402
from learned_rule import FEATURES, THETA_HEUR  # noqa: E402

OUT = os.path.join(HERE, "tables")
os.makedirs(OUT, exist_ok=True)

SC = {"S01_nominal": "S01 nominal", "S02_load_1.5x": "S02 load 1.5$\\times$",
      "S03_load_2.0x": "S03 load 2$\\times$", "S04_fail_edge1": "S04 edge\\_1 fails",
      "S05_fail_both_edges": "S05 both edges fail", "S06_cloud_link_degraded": "S06 cloud link",
      "S07_bursty": "S07 bursty", "S08_ai_heavy_mix": "S08 AI-heavy",
      "S09_topo_6edge_2.0x": "S09 6-edge 2$\\times$", "S10_topo_2small": "S10 2 small edges",
      "S11_compound": "S11 compound"}
SCEN = list(SC)

rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "v2", "final.csv"))))
data = defaultdict(dict)
for r in rows:
    data[(r["scenario"], r["policy"])][int(r["seed"])] = r


def mean(s, p, m):
    return st.mean(float(r[m]) for r in data[(s, p)].values())


def write(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", name)


# ---------------------------------------------------------------- objective
POL = [("reservation_eft", "R-EFT"), ("es_rule_run0", "ES0"), ("es_rule_run1", "ES1"),
       ("es_rule_run2", "ES2"), ("oracle_myopic_pa", "PA-or."), ("oracle_myopic_fifo", "FIFO-or."),
       ("oracle_batchwindow", "BW-or."), ("type_aware", "Type"), ("q_legacy", "Q"), ("dqn_legacy", "DQN")]
lines = []
for s in SCEN:
    vals = [mean(s, p, "objective") for p, _ in POL]
    best = min(vals)
    cells = [(f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}") for v in vals]
    lines.append(f"{SC[s]} & " + " & ".join(cells) + r" \\")
head = " & ".join(lab for _, lab in POL)
write("tab_objective.tex",
      "\\begin{tabular}{l" + "r" * len(POL) + "}\n\\toprule\nScenario & " + head + r" \\" + "\n\\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- paired differences vs R-EFT
ref = "reservation_eft"
CMP = [("es_rule_run0", "ES run 0"), ("es_rule_run1", "ES run 1"), ("es_rule_run2", "ES run 2"),
       ("oracle_batchwindow", "BW oracle")]
tally = {p: [0, 0, 0] for p, _ in CMP}
lines = []
for s in SCEN:
    cells = []
    for p, _ in CMP:
        seeds = sorted(set(data[(s, ref)]) & set(data[(s, p)]))
        d = [float(data[(s, p)][k]["objective"]) - float(data[(s, ref)][k]["objective"]) for k in seeds]
        m, lo, hi = bootstrap_ci(d, n=20000)
        rm = st.mean(float(data[(s, ref)][k]["objective"]) for k in seeds)
        rel = 100 * m / rm
        if hi < 0 and -rel >= 1.0:
            v, i = "W", 0
        elif lo > 0 and rel >= 1.0:
            v, i = "L", 2
        else:
            v, i = "T", 1
        tally[p][i] += 1
        cells.append(f"${rel:+.1f}$ {v}")
    lines.append(f"{SC[s]} & " + " & ".join(cells) + r" \\")
lines.append("\\midrule")
lines.append("W/T/L & " + " & ".join(f"{w}/{t}/{l}" for (w, t, l) in (tally[p] for p, _ in CMP)) + r" \\")
write("tab_paired.tex",
      "\\begin{tabular}{l" + "r" * len(CMP) + "}\n\\toprule\nScenario & " + " & ".join(l for _, l in CMP)
      + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump({p: tally[p] for p, _ in CMP}, open(os.path.join(OUT, "tally.json"), "w"))

# ---------------------------------------------------------------- miss / latency in stress scenarios
lb = defaultdict(list)
for r in csv.DictReader(open(os.path.join(ROOT, "results", "v2", "lower_bound.csv"))):
    lb[r["scenario"]].append(float(r["lb_miss_rate"]))
lines = []
for s in ["S03_load_2.0x", "S08_ai_heavy_mix", "S09_topo_6edge_2.0x", "S11_compound"]:
    for p, lab in [("reservation_eft", "R-EFT"), ("es_rule_run1", "ES1"), ("es_rule_run2", "ES2")]:
        lines.append(f"{SC[s] if lab == 'R-EFT' else ''} & {lab} & {100 * mean(s, p, 'miss_rate'):.2f} & "
                     f"{100 * mean(s, p, 'miss_rate_micro'):.2f} & {100 * mean(s, p, 'miss_rate_ai'):.2f} & "
                     f"{mean(s, p, 'mean_latency_ai_ms'):.0f} & {mean(s, p, 'p99_latency_micro_ms'):.1f} & "
                     f"{(100 * st.mean(lb[s])):.2f}" + r" \\" if lab == "R-EFT" else
                     f" & {lab} & {100 * mean(s, p, 'miss_rate'):.2f} & {100 * mean(s, p, 'miss_rate_micro'):.2f} & "
                     f"{100 * mean(s, p, 'miss_rate_ai'):.2f} & {mean(s, p, 'mean_latency_ai_ms'):.0f} & "
                     f"{mean(s, p, 'p99_latency_micro_ms'):.1f} & " + r" \\")
    lines.append("\\midrule")
lines = lines[:-1]
write("tab_miss.tex",
      "\\begin{tabular}{llrrrrrr}\n\\toprule\nScenario & Policy & Miss & Miss$_\\mu$ & Miss$_a$ & "
      "$\\bar L_a$ & p99$_\\mu$ & LB \\\\\n & & (\\%) & (\\%) & (\\%) & (ms) & (ms) & (\\%) \\\\\n\\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- mechanism decomposition (S03)
s = "S03_load_2.0x"
mech = {p: 100 * mean(s, p, "miss_rate_micro") for p in ("oracle_myopic_fifo", "oracle_myopic_pa", "reservation_eft")}
json.dump(mech, open(os.path.join(OUT, "mechanism_s03.json"), "w"), indent=1)

# ---------------------------------------------------------------- predictor accuracy
lines = []
for r in csv.DictReader(open(os.path.join(ROOT, "results", "v2", "predictor_accuracy.csv"))):
    tt = "microservice" if r["task_type"] == "MICROSERVICE" else "AI task"
    pol = {"greedy_queue": "greedy-queue", "oracle_myopic_fifo": "FIFO oracle"}[r["policy"]]
    lines.append(f"{float(r['load']):.1f}$\\times$ & {pol} & {tt} & {int(r['n']):,} & "
                 f"{float(r['mae_legacy_fifo_ms']):.2f} & {float(r['mae_priority_aware_ms']):.2f} & "
                 f"{100 * float(r['exact_fraction_priority_aware']):.1f}" + r" \\")
write("tab_predictor.tex",
      "\\begin{tabular}{lllrrrr}\n\\toprule\nLoad & Trajectory & Class & $n$ & FIFO MAE & PA MAE & Exact \\\\\n"
      " & & & & (ms) & (ms) & (\\%) \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- queueing validation
lines = []
for r in csv.DictReader(open(os.path.join(ROOT, "results", "v2", "queueing_validation.csv"))):
    label = (r["check"].replace("Pollaczek-Khinchine", "P--K")
             .replace("Cobham priority, class 0 (microservice)", "Cobham, class 0 ($\\mu$)")
             .replace("Cobham priority, class 1 (AI)", "Cobham, class 1 ($a$)"))
    lines.append(f"{label} & {float(r['rho']):.2f} & "
                 f"{float(r['theory_ms']):.3f} & {float(r['sim_ms']):.3f} & ${100 * float(r['rel_error']):+.2f}$"
                 + r" \\")
write("tab_queueing.tex",
      "\\begin{tabular}{lrrrr}\n\\toprule\nCheck & $\\rho$ & Theory (ms) & Sim. (ms) & Error (\\%) \\\\\n"
      "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- learned weights
logs = [json.load(open(os.path.join(ROOT, "models", f"es_rule_heur_run{k}_log.json"))) for k in range(3)]
NAMES = {"lat_ratio": "latency/deadline", "lateness": "lateness", "edge_late85": "edge, ratio$>$0.85",
         "energy": "energy", "is_cloud": "is cloud", "micro_backlog": "micro backlog/core",
         "ai_occupancy": "AI occupancy/core", "edge_resv_lt1": "edge, $<$1 AI-free core",
         "edge_resv_lt3": "edge, $<$3 AI-free cores", "degraded": "capacity lost"}
lines = []
for j, f in enumerate(FEATURES):
    for t, off in (("$\\mu$", 0), ("$a$", 10)):
        init = THETA_HEUR[off + j]
        th = [L["best_theta"][off + j] for L in logs]
        lines.append(f"{NAMES[f]} & {t} & ${init:.2f}$ & " + " & ".join(f"${x:.2f}$" for x in th) + r" \\")
write("tab_weights.tex",
      "\\begin{tabular}{llrrrr}\n\\toprule\nFeature & Type & Init & Run 0 & Run 1 & Run 2 \\\\\n\\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
meta = {k: dict(best_gen=L["best_gen"], best_val=L["best_val"], base_val=L["base_val"], wall_s=L["wall_s"],
                init_val=L["val"][0]["val_objective"]) for k, L in enumerate(logs)}
json.dump(meta, open(os.path.join(OUT, "es_meta.json"), "w"), indent=1)
print(json.dumps(meta, indent=1))
print("tally", tally)
print("mechanism S03", mech)
