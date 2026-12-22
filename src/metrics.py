"""QWK / macro-F1 / macro-AUC / ECE and clustered bootstrap CIs on out-of-fold predictions."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def compute_metrics(y: np.ndarray, probs: np.ndarray, pred: np.ndarray | None = None) -> dict:
    pred = probs.argmax(1) if pred is None else pred
    present = np.unique(y)
    try:  # macro OvR AUC over the classes present in y (a fold can lack a rare class)
        auc = float(np.mean([roc_auc_score(y == c, probs[:, c]) for c in present if 0 < (y == c).sum() < len(y)]))
    except ValueError:
        auc = float("nan")
    return dict(qwk=float(cohen_kappa_score(y, pred, weights="quadratic")),
                macro_f1=float(f1_score(y, pred, average="macro", labels=list(range(probs.shape[1])), zero_division=0)),
                auc=auc, ece=ece(probs, y), acc=float((pred == y).mean()))


def bootstrap_ci(y, probs, pred=None, groups=None, n_boot=2000, seed=0, metrics=("qwk", "macro_f1", "auc", "ece")):
    """95% CI by resampling duplicate-clusters (groups) rather than images, so near-duplicates are not split."""
    rng = np.random.default_rng(seed)
    g = np.arange(len(y)) if groups is None else np.asarray(groups)
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ug))]
    out = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        r = compute_metrics(y[idx], probs[idx], None if pred is None else pred[idx])
        for m in metrics:
            out[m].append(r[m])
    return {m: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for m, v in out.items()}
