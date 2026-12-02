"""
make_figures.py
===============
Regenerates every paper figure from the result CSVs / training logs.

    python make_figures.py --suite results/v2/final.csv --out figures/
"""

import argparse
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})

LABEL = {
    "type_aware": "Type-aware rule", "greedy_queue": "Greedy-queue", "round_robin": "Round-robin",
    "oracle_myopic_fifo": "Myopic oracle (legacy FIFO model)", "oracle_myopic_pa": "Myopic oracle (priority-aware)",
    "oracle_batchwindow": "Batch-window oracle", "q_legacy": "Q-learning (legacy)", "dqn_legacy": "DQN (legacy)",
    "gated_legacy": "Gated (legacy)", "reservation_eft": "Reservation-EFT (strong heuristic)",
    "afterstate": "Afterstate-PI (ours)",
    "es_rule_run0": "ES rule (run 0)", "es_rule_run1": "ES rule (run 1)", "es_rule_run2": "ES rule (run 2)",
}
SHORT = {s: s.split("_", 1)[1] for s in []}


def load_suite(paths):
    agg = defaultdict(list)
    for p in paths:
        for r in csv.DictReader(open(p)):
            agg[(r["scenario"], r["policy"])].append(r)
    return agg


def mean(agg, s, p, m):
    xs = [float(r[m]) for r in agg.get((s, p), [])]
    return st.mean(xs) if xs else float("nan")


def fig_mechanism(agg, out):
    scen = ["S02_load_1.5x", "S03_load_2.0x", "S06_cloud_link_degraded", "S07_bursty", "S08_ai_heavy_mix",
            "S09_topo_6edge_2.0x", "S11_compound"]
    pols = ["oracle_myopic_fifo", "oracle_myopic_pa", "type_aware", "reservation_eft"]
    colors = ["#c0504d", "#e39b5b", "#8c8c8c", "#2e75b6"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w = 0.2
    for i, (p, c) in enumerate(zip(pols, colors)):
        ys = [100 * mean(agg, s, p, "miss_rate_micro") for s in scen]
        ax.bar([k + (i - 1.5) * w for k in range(len(scen))], ys, w, label=LABEL[p], color=c)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels([s.split("_", 1)[1].replace("_", " ") for s in scen], rotation=20, ha="right")
    ax.set_ylabel("Microservice deadline misses (%)")
    ax.set_title("Why the myopic oracle collapses: wrong cost model, then myopia")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.savefig(os.path.join(out, "fig_mechanism.png"))
    plt.close(fig)


def fig_heatmap(agg, out, metric="objective", policies=None):
    scen = sorted({s for s, _ in agg})
    pols = policies or sorted({p for _, p in agg})
    M = [[mean(agg, s, p, metric) for p in pols] for s in scen]
    # colour = % worse than the best policy in that row (clipped at 25%), so
    # small differences stay visible despite large outliers; numbers are raw means
    C = []
    for row in M:
        b = min(v for v in row if v == v)
        C.append([min(25.0, 100.0 * (v - b) / b) if b > 0 else (0.0 if v == b else 25.0) for v in row])
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(pols), 0.5 + 0.38 * len(scen)))
    im = ax.imshow(C, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=25)
    for i in range(len(scen)):
        row = M[i]
        best = min(v for v in row if v == v)
        for j, v in enumerate(row):
            txt = f"{100 * v:.1f}" if "rate" in metric else f"{v:.3f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    fontweight="bold" if v == best else "normal")
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels([LABEL.get(p, p) for p in pols], rotation=30, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(scen)))
    ax.set_yticklabels(scen, fontsize=7.5)
    ax.set_title(f"{metric} by scenario (mean over 20 evaluation seeds; bold = best;\n"
                 f"colour = % worse than the row's best, capped at 25%)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("% worse than best in row")
    fig.savefig(os.path.join(out, f"fig_heatmap_{metric}.png"))
    plt.close(fig)


def fig_predictor(out):
    path = os.path.join(ROOT, "results", "v2", "predictor_accuracy.csv")
    if not os.path.exists(path):
        return
    rows = list(csv.DictReader(open(path)))
    labels = [f"{r['task_type'][:5].lower()} @{r['load']}x" for r in rows]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    x = range(len(rows))
    ax.bar([k - 0.2 for k in x], [float(r["mae_legacy_fifo_ms"]) for r in rows], 0.4,
           label="Legacy FIFO projection", color="#c0504d")
    ax.bar([k + 0.2 for k in x], [float(r["mae_priority_aware_ms"]) for r in rows], 0.4,
           label="Priority-aware replay (ours)", color="#2e75b6")
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Wait-time prediction MAE (ms, log)")
    ax.set_title("Cost-model error: the legacy reward was off by up to three orders of magnitude")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, "fig_predictor_accuracy.png"))
    plt.close(fig)


def fig_learning(out):
    logs = sorted(glob.glob(os.path.join(ROOT, "models", "es_rule_heur_run*_log.json")))
    if not logs:
        return
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ref = None
    for p in logs:
        L = json.load(open(p))
        xs = [v["gen"] for v in L["val"]]
        ax.plot(xs, [v["val_objective"] for v in L["val"]], marker="o", ms=3, lw=1,
                label=f"ES run {L['run']}")
        ref = L.get("base_val", ref)
    if ref is not None:
        ax.axhline(ref, color="k", ls="--", lw=1, label="Reservation-EFT")
    ax.set_xlabel("ES generation")
    ax.set_ylabel("Validation objective (lower = better)")
    ax.set_title("ES training from the heuristic initialisation\n"
                 "(validation uses the original objective; see paper Sec. VIII-C)")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(os.path.join(out, "fig_learning_curves.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", nargs="+", required=True)
    ap.add_argument("--policies", nargs="*", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    agg = load_suite(a.suite)
    fig_mechanism(agg, a.out)
    for m in ("objective", "miss_rate", "miss_rate_micro", "miss_rate_ai"):
        if all(m in rs[0] for rs in agg.values()):
            fig_heatmap(agg, a.out, m, a.policies)
    fig_predictor(a.out)
    fig_learning(a.out)
    print(f"figures -> {a.out}")


if __name__ == "__main__":
    main()
