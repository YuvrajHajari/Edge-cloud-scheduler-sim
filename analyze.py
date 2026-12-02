"""
analyze.py
==========
Builds every results table from the suite CSVs (single source of truth).

    python analyze.py results/v2/final.csv --ref reservation_eft --out results/v2/tables.md

For each scenario x policy: mean over evaluation seeds with a 95% bootstrap
CI. For each policy vs the reference: SEED-PAIRED difference (same seed =>
identical arrival sequence) with a 95% bootstrap CI, and a
win/tie/loss verdict that only counts a win or loss when the CI excludes 0.
"""

import argparse
import csv
import random
from collections import defaultdict

METRICS = ["objective", "miss_rate", "miss_rate_micro", "miss_rate_ai", "p99_latency_micro_ms",
           "mean_energy_mj", "completion_rate"]
PCT = {"miss_rate", "miss_rate_micro", "miss_rate_ai", "completion_rate"}


def bootstrap_ci(xs, n=4000, seed=0):
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(xs) / k, means[int(0.025 * n)], means[int(0.975 * n) - 1]


def load(paths):
    rows = []
    for p in paths:
        rows += list(csv.DictReader(open(p)))
    data = defaultdict(dict)   # (scenario, policy) -> {seed: row}
    for r in rows:
        data[(r["scenario"], r["policy"])][int(r["seed"])] = r
    return data


def fmt(v, metric):
    return f"{100 * v:.1f}%" if metric in PCT else f"{v:.3f}" if v < 10 else f"{v:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--ref", default="reservation_eft")
    ap.add_argument("--policies", nargs="*", default=None)
    ap.add_argument("--lower-bound", default="results/v2/lower_bound.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-effect", type=float, default=1.0,
                    help="practical-equivalence band, %% of the reference objective")
    ap.add_argument("--boot", type=int, default=20000)
    a = ap.parse_args()

    data = load(a.csvs)
    scenarios = sorted({s for s, _ in data})
    policies = a.policies or sorted({p for _, p in data})
    out = []

    lb = defaultdict(list)
    try:
        for r in csv.DictReader(open(a.lower_bound)):
            lb[r["scenario"]].append(float(r["lb_miss_rate"]))
    except FileNotFoundError:
        pass

    for metric in METRICS:
        out.append(f"\n### {metric} (mean [95% CI] over seeds)\n")
        head = "| scenario | " + " | ".join(policies) + (" | lower bound |" if metric == "miss_rate" and lb else " |")
        out.append(head)
        out.append("|" + "---|" * (len(policies) + 1 + (1 if metric == "miss_rate" and lb else 0)))
        for s in scenarios:
            cells = []
            for p in policies:
                runs = data.get((s, p), {})
                xs = [float(r[metric]) for r in runs.values()]
                if not xs:
                    cells.append("-")
                    continue
                m, lo, hi = bootstrap_ci(xs)
                cells.append(f"{fmt(m, metric)} [{fmt(lo, metric)}, {fmt(hi, metric)}]")
            line = f"| {s} | " + " | ".join(cells)
            if metric == "miss_rate" and lb:
                line += f" | {fmt(sum(lb[s]) / len(lb[s]), metric)}"
            out.append(line + " |")

    out.append(f"\n### Seed-paired difference vs `{a.ref}` on objective: relative effect and "
               f"95% CI of the absolute difference (negative = better than ref)\n")
    out.append("| scenario | " + " | ".join(p for p in policies if p != a.ref) + " |")
    out.append("|" + "---|" * len(policies))
    tally = defaultdict(lambda: [0, 0, 0])
    for s in scenarios:
        ref = data.get((s, a.ref), {})
        cells = []
        for p in policies:
            if p == a.ref:
                continue
            runs = data.get((s, p), {})
            seeds = sorted(set(ref) & set(runs))
            if not seeds:
                cells.append("-")
                continue
            d = [float(runs[k]["objective"]) - float(ref[k]["objective"]) for k in seeds]
            m, lo, hi = bootstrap_ci(d, n=a.boot)
            ref_mean = sum(float(ref[k]["objective"]) for k in seeds) / len(seeds)
            rel = 100.0 * m / ref_mean
            # WIN/LOSS only if the CI excludes 0 AND the effect exceeds the
            # practical-equivalence band (|effect| >= min_effect % of ref)
            if hi < 0 and -rel >= a.min_effect:
                verdict = "WIN"
            elif lo > 0 and rel >= a.min_effect:
                verdict = "LOSS"
            else:
                verdict = "tie"
            tally[p][0 if verdict == "WIN" else 2 if verdict == "LOSS" else 1] += 1
            cells.append(f"{rel:+.1f}% [{lo:+.3f}, {hi:+.3f}] {verdict}")
        out.append(f"| {s} | " + " | ".join(cells) + " |")
    out.append(f"\n**Win / tie / loss vs reference across scenarios** (95% CI excludes 0 AND |effect| "
               f">= {a.min_effect:g}% of reference; {a.boot} bootstrap resamples, no multiple-comparison "
               f"correction, n = 20 seeds):\n")
    for p, (w, t, l) in sorted(tally.items()):
        out.append(f"- `{p}`: {w} wins, {t} ties, {l} losses")

    text = "\n".join(out)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
