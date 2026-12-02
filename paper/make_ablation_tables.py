"""Tables and numbers for the post-hoc backlog ablation and the S11 fresh-seed
replication (paper Sec. VII-G).

    python paper/make_ablation_tables.py  ->  paper/tables/tab_ablation.tex, ablation.json

Sources: results/v2/final.csv, results/v2/ablation_backlog.csv (suite, seeds
1000-1019), results/v2/s11_fresh_seeds.csv (S11, seeds 2000-2019, never used
before), results/v2/tune_reservation_eft_backlog.json.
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


def load(*names):
    d = defaultdict(dict)
    for n in names:
        for r in csv.DictReader(open(os.path.join(ROOT, "results", "v2", n))):
            d[(r["scenario"], r["policy"])][int(r["seed"])] = r
    return d


def paired(d, s, p, ref="reservation_eft"):
    seeds = sorted(set(d[(s, ref)]) & set(d[(s, p)]))
    diff = [float(d[(s, p)][k]["objective"]) - float(d[(s, ref)][k]["objective"]) for k in seeds]
    m, lo, hi = bootstrap_ci(diff, n=20000)
    rm = st.mean(float(d[(s, ref)][k]["objective"]) for k in seeds)
    rel = 100 * m / rm
    v = "W" if (hi < 0 and -rel >= 1) else ("L" if (lo > 0 and rel >= 1) else "T")
    better = sum(1 for x in diff if x < 0)
    return rel, v, better, len(seeds)


ev = load("final.csv", "ablation_backlog.csv")
fr = load("s11_fresh_seeds.csv")
SC = ["S01_nominal", "S02_load_1.5x", "S03_load_2.0x", "S04_fail_edge1", "S05_fail_both_edges",
      "S06_cloud_link_degraded", "S07_bursty", "S08_ai_heavy_mix", "S09_topo_6edge_2.0x", "S10_topo_2small",
      "S11_compound"]
LAB = {"S01_nominal": "S01", "S02_load_1.5x": "S02", "S03_load_2.0x": "S03", "S04_fail_edge1": "S04",
       "S05_fail_both_edges": "S05", "S06_cloud_link_degraded": "S06", "S07_bursty": "S07",
       "S08_ai_heavy_mix": "S08", "S09_topo_6edge_2.0x": "S09", "S10_topo_2small": "S10",
       "S11_compound": "S11"}
POL = [("reservation_eft_backlog", "R-EFT+backlog"), ("es_rule_run0", "ES 0"), ("es_rule_run1", "ES 1"),
       ("es_rule_run2", "ES 2")]
out = {"suite": {}, "s11_fresh": {}, "s11_eval_per_seed": {}}
lines, tally = [], {p: [0, 0, 0] for p, _ in POL}
for s in SC:
    cells = []
    for p, _ in POL:
        rel, v, better, n = paired(ev, s, p)
        tally[p]["WTL".index(v)] += 1
        out["suite"].setdefault(s, {})[p] = dict(rel=rel, verdict=v)
        cells.append(f"${rel:+.1f}$ {v}")
    lines.append(f"{LAB[s]} & " + " & ".join(cells) + r" \\")
lines.append("\\midrule")
lines.append("W/T/L & " + " & ".join("{}/{}/{}".format(*tally[p]) for p, _ in POL) + r" \\")
fresh_cells = []
for p, _ in POL:
    rel, v, better, n = paired(fr, "S11_compound", p)
    out["s11_fresh"][p] = dict(rel=rel, verdict=v, seeds_better=better, n=n)
    fresh_cells.append(f"${rel:+.1f}$ {v}")
for p in ():
    rel, v, better, n = paired(fr, "S11_compound", p)
    out["s11_fresh"][p] = dict(rel=rel, verdict=v, seeds_better=better, n=n)
lines.append("S11, fresh seeds & " + " & ".join(fresh_cells) + r" \\")
for p in ("reservation_eft_backlog", "es_rule_run0", "es_rule_run1", "es_rule_run2"):
    rel, v, better, n = paired(ev, "S11_compound", p)
    out["s11_eval_per_seed"][p] = dict(seeds_better=better, n=n)
# S11 microservice misses and overall misses for the backlog rule
for name, d in (("eval", ev), ("fresh", fr)):
    for p in ("reservation_eft", "reservation_eft_backlog", "es_rule_run1", "es_rule_run2"):
        rows = d[("S11_compound", p)].values()
        out.setdefault(f"s11_{name}_miss", {})[p] = dict(
            micro=100 * st.mean(float(r["miss_rate_micro"]) for r in rows),
            overall=100 * st.mean(float(r["miss_rate"]) for r in rows))
out["tally"] = tally
out["tuning"] = json.load(open(os.path.join(ROOT, "results", "v2", "tune_reservation_eft_backlog.json")))
with open(os.path.join(HERE, "tables", "tab_ablation.tex"), "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{lrrrr}\n\\toprule\nScenario & " + " & ".join(l for _, l in POL) + r" \\" +
            "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump(out, open(os.path.join(HERE, "tables", "ablation.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("s11_fresh", "s11_eval_per_seed", "s11_eval_miss", "s11_fresh_miss",
                                       "tally")}, indent=1))
