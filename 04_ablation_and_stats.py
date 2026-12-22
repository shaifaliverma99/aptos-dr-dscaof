#!/usr/bin/env python
"""Compare experiments from OOF predictions: effect sizes + 95% clustered-bootstrap CIs (no n=5 Wilcoxon).

  python 04_ablation_and_stats.py --runs runs --ref dscaof_cross_attn_hybrid_ben_512 \
      --vs resnet50_ce_ben_512 dscaof_concat_hybrid_ben_512 ...      (default: --vs = every other experiment)

Outputs (in --out): summary_table.csv (fold-level mean±std, pooled-OOF + CI), paired_differences.csv.

Paired bootstrap: each replicate resamples duplicate-clusters ONCE and applies the same resample to both
models and every seed; the replicate's effect = mean over seeds of (metric_ref - metric_other).
The CI therefore reflects test-set sampling uncertainty. Training-seed variance is reported separately
(seed_std) and is NOT inside the CI.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import compute_metrics

K = 5
PC = [f"p{c}" for c in range(K)]
METRICS = ["qwk", "macro_f1", "auc", "ece"]


def load_exp(d: Path):
    """-> {seed: DataFrame indexed by image_id}"""
    out = {}
    for f in sorted(d.glob("oof_seed*.csv")):
        df = pd.read_csv(f)
        if df.fold.nunique() < 5: print(f"  [warn] {d.name} {f.name}: only {df.fold.nunique()} folds")
        out[int(f.stem.replace("oof_seed", ""))] = df.set_index("image_id").sort_index()
    return out


def fold_table(name, exp, ci):
    pf = pd.read_csv  # noqa
    rows = []
    for s, df in exp.items():
        for f, d in df.groupby("fold"):
            rows.append(dict(seed=s, fold=f, **compute_metrics(d.label.values, d[PC].values)))
    pf = pd.DataFrame(rows)
    pooled = [compute_metrics(df.label.values, df[PC].values) for df in exp.values()]
    r = dict(experiment=name, n_seeds=len(exp), n_runs=len(pf))
    for m in METRICS:
        r[f"{m}_fold_mean±std"] = f"{pf[m].mean():.4f} ± {pf[m].std():.4f}"
        pm = np.array([p[m] for p in pooled])
        r[f"{m}_pooled"] = round(float(pm.mean()), 4)
        r[f"{m}_seed_std"] = round(float(pm.std(ddof=1)) if len(pm) > 1 else np.nan, 4)
        r[f"{m}_ci95"] = f"[{ci[m][0]:.4f}, {ci[m][1]:.4f}]"
    return r


def paired_boot(exps: dict, n_boot: int, seed: int):
    """exps: {name: {seed: df}}. Returns per-replicate metric values {name: array[n_boot, n_metrics]} (seed-averaged)."""
    names = list(exps)
    seeds = sorted(set.intersection(*[set(e) for e in exps.values()]))
    base = exps[names[0]][seeds[0]]
    for n in names:
        for s in seeds:
            assert exps[n][s].index.equals(base.index), f"{n} seed{s}: image set differs from reference"
    cl = base["cluster_id"].values if "cluster_id" in base else np.arange(len(base))
    ug, inv = np.unique(cl, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ug))]
    y = base.label.values
    P = {n: {s: exps[n][s][PC].values for s in seeds} for n in names}
    rng = np.random.default_rng(seed)
    res = {n: np.zeros((n_boot, len(METRICS))) for n in names}
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        for n in names:
            vals = [compute_metrics(y[idx], P[n][s][idx]) for s in seeds]
            res[n][b] = [np.mean([v[m] for v in vals]) for m in METRICS]
    return res, seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--ref", required=True, help="reference experiment (the proposed model / ablation baseline)")
    ap.add_argument("--vs", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="stats")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out); out.mkdir(exist_ok=True)
    allx = sorted(p.name for p in runs.iterdir() if p.is_dir() and list(p.glob("oof_seed*.csv")))
    vs = a.vs if a.vs else [n for n in allx if n != a.ref]
    names = [a.ref] + vs
    exps = {n: load_exp(runs / n) for n in names}
    for n, e in exps.items(): assert e, f"no oof_seed*.csv in {runs/n}"
    boot, seeds = paired_boot(exps, a.n_boot, a.seed)
    print(f"seeds used for paired stats: {seeds}")

    summ, diffs = [], []
    for n in names:
        ci = {m: tuple(np.percentile(boot[n][:, i], [2.5, 97.5])) for i, m in enumerate(METRICS)}
        summ.append(fold_table(n, {s: exps[n][s] for s in seeds}, ci))
    for n in vs:
        r = dict(ref=a.ref, other=n)
        for i, m in enumerate(METRICS):
            d = boot[a.ref][:, i] - boot[n][:, i]
            lo, hi = np.percentile(d, [2.5, 97.5])
            r[f"d_{m}"] = round(float(d.mean()), 4)
            r[f"d_{m}_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
            r[f"d_{m}_excl0"] = bool(lo > 0 or hi < 0)
        diffs.append(r)
    S, D = pd.DataFrame(summ), pd.DataFrame(diffs)
    S.to_csv(out / "summary_table.csv", index=False); D.to_csv(out / "paired_differences.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print("\n== per-experiment ==");  print(S[["experiment"] + [c for m in METRICS for c in (f"{m}_fold_mean±std", f"{m}_ci95")]].to_string(index=False))
    print(f"\n== {a.ref} minus other (positive qwk/f1/auc = ref better; for ece, NEGATIVE = ref better) ==")
    print(D[["other"] + [c for m in METRICS for c in (f"d_{m}", f"d_{m}_ci95")]].to_string(index=False))


if __name__ == "__main__":
    main()
