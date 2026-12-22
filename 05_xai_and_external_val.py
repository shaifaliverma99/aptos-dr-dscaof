#!/usr/bin/env python
"""Zero-shot IDRiD validation + calibration + XAI (Grad-CAM++ and G->L cross-attention maps).

  python 05_xai_and_external_val.py --runs runs --csv aptos_clean_folds.csv \
      --idrid-csv idrid_manifest.csv --idrid-overlap idrid_vs_aptos_overlap.csv
  (--skip-xai / --skip-ext to run one half only)

Nothing is trained or tuned on IDRiD: checkpoints are applied as-is, argmax decision, no threshold changes.
Artifacts in --out (stats/): external_validation.csv, per_class_idrid.csv, confusion_idrid.png,
reliability.png (300 dpi), idrid_probs_<exp>.npz, xai_grid.png, xai_border_mass.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score

from src.ckpt import K, list_ckpts, load_cfg, load_idrid, load_model, predict_logits, probs_from_logits
from src.dataset import GpuNormalize, build_cache, load_folds, preprocess
from src.metrics import bootstrap_ci, brier, compute_metrics, confusion, ece, per_class_sens_spec

DEFAULT_EXPS = ["dscaof_cross_attn_hybrid_ben_512", "resnet50_ce_ben_512",
                "efficientnetv2_s_ce_ben_512", "swinv2_tiny_ce_ben_512"]
PC = [f"p{c}" for c in range(K)]
SCALARS = ["qwk", "macro_f1", "weighted_f1", "auc", "ece", "brier", "acc"]


def full_metrics(y, probs):
    pred = probs.argmax(1)
    m = compute_metrics(y, probs)
    m["weighted_f1"] = float(f1_score(y, pred, average="weighted", zero_division=0))
    m["brier"] = brier(probs, y)
    return m


# ------------------------------------------------------------------------------------------ APTOS OOF
def load_oof(exp_dir: Path):
    """-> (list of per-seed pooled OOF frames indexed by image_id)"""
    per_seed = {}
    for f in sorted(exp_dir.glob("seed*/fold*/oof.csv")):
        per_seed.setdefault(int(f.parent.parent.name[4:]), []).append(pd.read_csv(f))
    return {s: pd.concat(v).set_index("image_id").sort_index() for s, v in per_seed.items()}


# ------------------------------------------------------------------------------------------ external eval
def idrid_probs(exp, a, idr, norm, dev):
    """probs [n_ckpt, N, K], plus (seed, fold) of each checkpoint. Cached to disk."""
    cache = Path(a.out) / f"idrid_probs_{exp}.npz"
    if cache.exists():
        z = np.load(cache); return z["P"], z["sf"]
    ed = Path(a.runs) / exp; cfg = load_cfg(ed); ck = list_ckpts(ed)
    assert ck, f"no checkpoints in {ed}"
    images = build_cache(idr, cfg["img_size"], cfg["preproc"], a.cache_dir)
    P, sf = [], []
    for seed, fold, path, _ in ck:
        model = load_model(cfg, path, dev)
        P.append(probs_from_logits(predict_logits(model, images, np.arange(len(idr)), norm, dev, a.batch_size)))
        sf.append((seed, fold)); del model; torch.cuda.empty_cache()
        print(f"  [{exp}] seed{seed} fold{fold} done", flush=True)
    P, sf = np.stack(P), np.array(sf)
    np.savez(cache, P=P, sf=sf)
    return P, sf


def external_eval(a, dev):
    idr = load_idrid(a.idrid_csv, a.idrid_overlap); y = idr.label.values
    print(f"[idrid] {len(idr)} images, class counts {np.bincount(y, minlength=K)}")
    norm = GpuNormalize(dev); rows, pcs, cms = [], [], {}
    rel = {}
    for exp in a.exps:
        P, sf = idrid_probs(exp, a, idr, norm, dev)
        oof = load_oof(Path(a.runs) / exp)
        # APTOS reference: per-seed pooled OOF (single model / image) and seed-ensembled OOF
        oof_single = [full_metrics(d.label.values, d[PC].values) for d in oof.values()]
        ids = sorted(set.intersection(*[set(d.index) for d in oof.values()]))
        oy = oof[next(iter(oof))].loc[ids].label.values
        oP = np.mean([d.loc[ids][PC].values for d in oof.values()], 0)
        oof_ens = full_metrics(oy, oP)
        oc = oof[next(iter(oof))].loc[ids]["cluster_id"].values if "cluster_id" in next(iter(oof.values())) else None

        single = [full_metrics(y, p) for p in P]
        ens = full_metrics(y, P.mean(0))
        seeds = sorted(set(sf[:, 0]))
        fold_ens = [full_metrics(y, P[sf[:, 0] == s].mean(0)) for s in seeds if (sf[:, 0] == s).sum() > 1]

        # bootstrap: IDRiD images and APTOS OOF clusters resampled independently
        rng = np.random.default_rng(a.seed)
        og = oc if oc is not None else np.arange(len(oy))
        ug, inv = np.unique(og, return_inverse=True); mem = [np.flatnonzero(inv == i) for i in range(len(ug))]
        PE = P.mean(0); pe = PE.argmax(1); op = oP.argmax(1)
        drops, boots = [], {m: [] for m in ("qwk", "macro_f1", "auc", "ece", "brier")}
        for _ in range(a.n_boot):
            i = rng.integers(0, len(y), len(y))
            j = np.concatenate([mem[k] for k in rng.integers(0, len(ug), len(ug))])
            mi = full_metrics(y[i], PE[i])
            for m in boots: boots[m].append(mi[m])
            drops.append(cohen_kappa_score(oy[j], op[j], weights="quadratic") - mi["qwk"])
        ci = lambda v: f"[{np.nanpercentile(v, 2.5):.4f}, {np.nanpercentile(v, 97.5):.4f}]"

        r = dict(experiment=exp, n_idrid=len(y), n_ckpts=len(P), aptos_oof_qwk_ens=round(oof_ens["qwk"], 4),
                 aptos_oof_qwk_single=round(np.mean([m["qwk"] for m in oof_single]), 4),
                 idrid_qwk_ens=round(ens["qwk"], 4), idrid_qwk_single_mean=round(np.mean([m["qwk"] for m in single]), 4),
                 idrid_qwk_single_std=round(np.std([m["qwk"] for m in single], ddof=1), 4) if len(single) > 1 else np.nan,
                 qwk_drop_ens=round(oof_ens["qwk"] - ens["qwk"], 4), qwk_drop_ens_ci95=ci(drops),
                 qwk_drop_single=round(np.mean([m["qwk"] for m in oof_single]) - np.mean([m["qwk"] for m in single]), 4))
        for m in SCALARS: r[f"idrid_{m}_ens"] = round(ens[m], 4)
        for m in boots: r[f"idrid_{m}_ens_ci95"] = ci(boots[m])
        for m in ("qwk", "macro_f1", "auc"):
            r[f"idrid_{m}_foldens_mean±std"] = (f"{np.mean([x[m] for x in fold_ens]):.4f} ± {np.std([x[m] for x in fold_ens], ddof=1):.4f}"
                                                 if len(fold_ens) > 1 else "n/a")
        rows.append(r)
        cm = confusion(y, pe, K); cms[exp] = cm
        pcs += [dict(experiment=exp, **d) for d in per_class_sens_spec(cm)]
        rel[exp] = (oP, oy, PE, y, oof_ens["ece"], ens["ece"], oof_ens["brier"], ens["brier"])
        pd.DataFrame(cm).to_csv(Path(a.out) / f"confusion_idrid_{exp}.csv")

    R = pd.DataFrame(rows); R.to_csv(Path(a.out) / "external_validation.csv", index=False)
    PCdf = pd.DataFrame(pcs); PCdf.to_csv(Path(a.out) / "per_class_idrid.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(R[["experiment", "aptos_oof_qwk_ens", "idrid_qwk_ens", "qwk_drop_ens", "qwk_drop_ens_ci95", "idrid_macro_f1_ens",
             "idrid_weighted_f1_ens", "idrid_auc_ens", "idrid_ece_ens", "idrid_brier_ens"]].to_string(index=False))
    print("\nper-class (sensitivity / specificity), IDRiD ensemble:")
    print(PCdf.pivot(index="experiment", columns="cls", values="sensitivity").round(3).to_string())
    plot_confusions(cms, Path(a.out) / "confusion_idrid.png"); plot_reliability(rel, Path(a.out) / "reliability.png")


def plot_confusions(cms, path):
    fig, ax = plt.subplots(1, len(cms), figsize=(4.2 * len(cms), 4), squeeze=False)
    for a_, (e, cm) in zip(ax[0], cms.items()):
        n = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        a_.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K): a_.text(j, i, cm[i, j], ha="center", va="center", color="w" if n[i, j] > .5 else "k", fontsize=8)
        a_.set(title=e.replace("_ben_512", ""), xlabel="predicted", ylabel="true", xticks=range(K), yticks=range(K))
        a_.title.set_fontsize(8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def reliab(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1); e = np.linspace(0, 1, bins + 1); xs, ys, ns = [], [], []
    for lo, hi in zip(e[:-1], e[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): xs.append(conf[m].mean()); ys.append((pred[m] == y[m]).mean()); ns.append(m.sum())
    return np.array(xs), np.array(ys), np.array(ns)


def plot_reliability(rel, path):
    fig, ax = plt.subplots(2, len(rel), figsize=(4.2 * len(rel), 7), squeeze=False, gridspec_kw=dict(height_ratios=[3, 1]))
    for c, (e, (oP, oy, iP, iy, e1, e2, b1, b2)) in enumerate(rel.items()):
        top, bot = ax[0, c], ax[1, c]
        top.plot([0, 1], [0, 1], "k--", lw=1)
        for (P, y, lab, col) in ((oP, oy, f"APTOS OOF (ECE {e1:.3f}, Brier {b1:.3f})", "tab:blue"),
                                 (iP, iy, f"IDRiD zero-shot (ECE {e2:.3f}, Brier {b2:.3f})", "tab:red")):
            x, yy, n = reliab(P, y); top.plot(x, yy, "o-", color=col, label=lab, ms=4)
            bot.hist(P.max(1), bins=15, range=(0, 1), alpha=.5, color=col, density=True)
        top.set(title=e.replace("_ben_512", ""), xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="accuracy")
        top.title.set_fontsize(9); top.legend(fontsize=6.5, loc="upper left"); bot.set(xlabel="confidence", ylabel="density")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


# ------------------------------------------------------------------------------------------ XAI
def gradcam_pp(model, x, S):
    """Grad-CAM++ on the projected LOCAL-stream map (B,D,H,W) w.r.t. the predicted class logit.
    Also returns the G->L attention-received map if the model has a g2l block."""
    feats = {}
    def hook(m, i, o):  # must return None (a returned value would replace the module output)
        feats["A"] = o; o.retain_grad()
    h = model.local.proj.register_forward_hook(hook)
    g2l = getattr(model, "g2l", None)
    if g2l is not None: g2l.store_attn = True
    model.zero_grad(); out = model(x); c = int(out[0, :K].argmax()); out[0, c].backward(); h.remove()
    A, g = feats["A"][0].detach(), feats["A"].grad[0]
    num, den = g ** 2, 2 * g ** 2 + A.sum((1, 2), keepdim=True) * g ** 3
    w = ((num / torch.where(den != 0, den, torch.ones_like(den))) * F.relu(g)).sum((1, 2))
    cam = F.relu((w[:, None, None] * A).sum(0))
    up = lambda m: F.interpolate(m[None, None], size=(S, S), mode="bilinear", align_corners=False)[0, 0]
    nrm = lambda m: (m - m.min()) / (m.max() - m.min() + 1e-8)
    att = None
    if g2l is not None:
        w_ = g2l.last_attn[0].mean(0); n = int(w_.numel() ** .5)  # attention RECEIVED per local token, mean over global queries
        att = nrm(up(w_.view(n, n).float())).cpu().numpy(); g2l.store_attn = False
    return nrm(up(cam)).cpu().numpy(), att, torch.softmax(out[0, :K].detach(), -1).cpu().numpy()


def ring_mass(cam, raw):
    """Share of CAM mass on the outer rim / outside the fundus disc, vs the area share of that region."""
    S = cam.shape[0]; yy, xx = np.mgrid[:S, :S]; r = np.hypot(yy - S / 2, xx - S / 2) / (S / 2)
    region = (r > 0.85) | (raw.max(2) <= 7)
    return float(cam[region].sum() / (cam.sum() + 1e-8)), float(region.mean())


def overlay(ax, raw, cam, title):
    ax.imshow(raw)
    if cam is not None: ax.imshow(cam, cmap="jet", alpha=0.45)
    ax.set_title(title, fontsize=7); ax.axis("off")


def xai(a, dev):
    exp = a.xai_exp or a.exps[0]; ed = Path(a.runs) / exp; cfg = load_cfg(ed); ck = list_ckpts(ed)
    if a.xai_seed is not None and a.xai_fold is not None:
        seed, fold, path, _ = next(c for c in ck if c[0] == a.xai_seed and c[1] == a.xai_fold)
    else:
        seed, fold, path, _ = max(ck, key=lambda c: np.nan_to_num(c[3], nan=-9))
    print(f"[xai] {exp} seed{seed} fold{fold} (held-out images of this fold only)")
    oof = pd.read_csv(ed / f"seed{seed}/fold{fold}/oof.csv")
    df = load_folds(a.csv or cfg["csv"], tuple(cfg["datasets"]) if cfg["datasets"] else None).set_index("image_id")
    oof["path"] = df.loc[oof.image_id, "path"].values; oof["conf"] = oof[PC].max(1)
    rng = np.random.default_rng(a.seed); picks = []
    for c in range(K):
        tp = oof[(oof.label == c) & (oof.pred == c)]
        if len(tp): picks.append((f"TP stage {c}", tp.sort_values("conf").iloc[-1] if a.pick == "confident" else tp.iloc[rng.integers(len(tp))]))
    bad = oof[(oof.label - oof.pred).abs() >= 2]
    if len(bad) < a.n_fail: bad = oof[oof.label != oof.pred].assign(e=lambda d: (d.label - d.pred).abs()).sort_values("e", ascending=False)
    for k in rng.permutation(len(bad))[:a.n_fail]:
        r = bad.iloc[k]; picks.append((f"FAIL true {r.label} -> pred {r.pred}", r))

    model = load_model(cfg, path, dev).float(); S = cfg["img_size"]; norm = GpuNormalize(dev)
    ncol = 3 if hasattr(model, "g2l") and model.g2l is not None else 2
    fig, ax = plt.subplots(len(picks), ncol, figsize=(3.2 * ncol, 3.2 * len(picks)), squeeze=False); mass = []
    for i, (tag, r) in enumerate(picks):
        raw = preprocess(r.path, S, "none"); inp = preprocess(r.path, S, cfg["preproc"])
        x = norm(torch.from_numpy(inp).permute(2, 0, 1)[None].to(dev))
        cam, att, p = gradcam_pp(model, x, S)
        sub = f"{tag} | {r.image_id} | p={p.max():.2f}"
        overlay(ax[i, 0], raw, None, sub); overlay(ax[i, 1], raw, cam, "Grad-CAM++ (local stream)")
        if att is not None: overlay(ax[i, 2], raw, att, "cross-attn G→L (attention received)")
        for name, m in (("gradcampp", cam), ("cross_attn", att)):
            if m is not None:
                f, area = ring_mass(m, raw); mass.append(dict(sample=r.image_id, kind=tag.split()[0], method=name, rim_mass=f, rim_area=area))
    fig.tight_layout(); fig.savefig(Path(a.out) / "xai_grid.png", dpi=200); plt.close(fig)
    M = pd.DataFrame(mass); M.to_csv(Path(a.out) / "xai_border_mass.csv", index=False)
    print("share of map mass on rim/outside disc (uniform map would give 'rim_area'):")
    print(M.groupby("method")[["rim_mass", "rim_area"]].mean().round(3).to_string())
    print("NOTE: attention weights and CAMs are descriptive, not causal; picks are", "most-confident" if a.pick == "confident" else "random", "(seeded) – state this in the paper.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="stats")
    ap.add_argument("--csv", default=None, help="APTOS folds csv (default: the one stored in each run's config)")
    ap.add_argument("--idrid-csv", default="idrid_manifest.csv"); ap.add_argument("--idrid-overlap", default="idrid_vs_aptos_overlap.csv")
    ap.add_argument("--cache-dir", default="cache"); ap.add_argument("--exps", nargs="+", default=DEFAULT_EXPS)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-ext", action="store_true"); ap.add_argument("--skip-xai", action="store_true")
    ap.add_argument("--xai-exp", default=None); ap.add_argument("--xai-seed", type=int); ap.add_argument("--xai-fold", type=int)
    ap.add_argument("--pick", default="random", choices=["random", "confident"]); ap.add_argument("--n-fail", type=int, default=4)
    a = ap.parse_args(); Path(a.out).mkdir(exist_ok=True); dev = torch.device("cuda")
    if not a.skip_ext: external_eval(a, dev)
    if not a.skip_xai: xai(a, dev)


if __name__ == "__main__":
    main()
