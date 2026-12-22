#!/usr/bin/env python
"""Unified trainer: baselines, DS-CAOF and ablations. seeds x folds, OOF predictions, curves, checkpoints.

  python train.py --model resnet50 --loss ce
  python train.py --model dscaof --fusion cross_attn --loss hybrid
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dataset import GpuNormalize, build_cache, class_weights, load_folds, make_loaders, mix_batch
from src.losses import build_loss, coral_decode, head_dim
from src.metrics import compute_metrics
from src.models import FUSIONS, TIMM_NAMES, build_model

K = 5


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="aptos_clean_folds.csv")
    p.add_argument("--datasets", nargs="*", default=["aptos"])
    p.add_argument("--out", default="runs")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--name", default=None, help="experiment name (default: derived from flags)")
    p.add_argument("--model", default="dscaof", choices=["resnet50", "efficientnetv2_s", "swinv2_tiny", "dscaof"])
    p.add_argument("--fusion", default="cross_attn", choices=FUSIONS)
    p.add_argument("--local", default="convnextv2_tiny", choices=["convnextv2_tiny", "efficientnetv2_s"])
    p.add_argument("--loss", default="hybrid", choices=["ce", "ce_w", "focal", "hybrid"])
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--lam", type=float, default=1.0, help="CORAL weight")
    p.add_argument("--preproc", default="ben", choices=["ben", "clahe", "none"])
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--mix", default="none", choices=["none", "mixup", "cutmix", "both"])
    p.add_argument("--mix-prob", type=float, default=0.5)
    p.add_argument("--mix-alpha", type=float, default=0.4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4, help="pretrained backbone LR")
    p.add_argument("--head-lr-mult", type=float, default=5.0)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--select", default="last", choices=["last", "best"],
                   help="last: report the final epoch (unbiased). best: epoch with best held-out QWK (optimistic, "
                        "because the held-out fold also picks the epoch).")
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="debug: use only N images")
    return p.parse_args(argv)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, norm, dev, ordinal, crit):
    model.eval()
    P, C, L = [], [], 0.0
    for x, y, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(norm(x.to(dev, non_blocking=True)))
        L += float(crit(out, y.to(dev))) * len(y)
        P.append(torch.softmax(out[:, :K].float(), -1).cpu())
        if ordinal:
            C.append(coral_decode(out[:, K:]).cpu())
    return torch.cat(P).numpy(), (torch.cat(C).numpy() if ordinal else None), L / len(loader.dataset)


def run_fold(a, df, images, seed, fold, exp_dir, dev, norm):
    rd = exp_dir / f"seed{seed}" / f"fold{fold}"
    if (rd / "metrics.json").exists():
        print(f"[skip] {rd} done"); return
    rd.mkdir(parents=True, exist_ok=True)
    seed_all(seed * 100 + fold)
    tl, vl, tr, va = make_loaders(df, images, fold, a.batch_size, a.num_workers, seed * 100 + fold)
    y_va = df.label.values[va]
    cw = class_weights(df.label.values[tr], K).to(dev)
    ordinal = a.loss == "hybrid"
    crit = build_loss(a.loss, cw, a.gamma, a.lam, K).to(dev)

    net = build_model(a.model, head_dim(a.loss, K), a.img_size, a.fusion, not a.no_pretrained, a.local).to(dev)
    net = net.to(memory_format=torch.channels_last)
    new_ids = {id(p) for p in net.new_params}
    groups = [{"params": [p for p in net.parameters() if id(p) not in new_ids], "lr": a.lr},
              {"params": net.new_params, "lr": a.lr * a.head_lr_mult}]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd, betas=(0.9, 0.999), fused=True)
    steps, warm = a.epochs * len(tl), int(a.warmup_epochs * len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    fwd = net if a.no_compile else torch.compile(net)

    curve, best = [], dict(qwk=-9, ep=-1)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train(); tot = n = 0
        for x, y, _ in tl:
            x, y = norm(x.to(dev, non_blocking=True)), y.to(dev, non_blocking=True)
            ya = yb = y; lam = 1.0
            if a.mix != "none" and np.random.rand() < a.mix_prob:
                m = a.mix if a.mix != "both" else random.choice(["mixup", "cutmix"])
                x, ya, yb, lam = mix_batch(x, y, m, a.mix_alpha)
            with torch.autocast("cuda", dtype=torch.bfloat16):  # BF16: no GradScaler needed
                out = fwd(x)
            loss = lam * crit(out, ya) + (1 - lam) * crit(out, yb) if lam < 1 else crit(out, ya)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
            opt.step(); sched.step()
            tot += loss.detach() * len(y); n += len(y)
        probs, cor, val_loss = predict(fwd, vl, norm, dev, ordinal, crit)
        m = compute_metrics(y_va, probs)
        curve.append(dict(epoch=ep + 1, train_loss=float(tot / n), val_loss=val_loss, **{f"val_{k}": v for k, v in m.items()},
                          **({"val_qwk_coral": compute_metrics(y_va, probs, cor)["qwk"]} if ordinal else {}),
                          lr=sched.get_last_lr()[0], sec=time.time() - t0))
        print(f"seed{seed} fold{fold} ep{ep+1:02d} loss {curve[-1]['train_loss']:.4f} qwk {m['qwk']:.4f} "
              f"f1 {m['macro_f1']:.4f} auc {m['auc']:.4f} ece {m['ece']:.4f} [{time.time()-t0:.0f}s]", flush=True)
        if m["qwk"] > best["qwk"]:
            best = dict(qwk=m["qwk"], ep=ep + 1, probs=probs, cor=cor)
            if a.select == "best":
                torch.save(net.state_dict(), rd / "best.pt")
    pd.DataFrame(curve).to_csv(rd / "curve.csv", index=False)
    if a.select == "last":
        torch.save(net.state_dict(), rd / "last.pt")
        sel = dict(ep=a.epochs, probs=probs, cor=cor)
    else:
        sel = best
    oof = pd.DataFrame({"image_id": df.image_id.values[va], "label": y_va, "fold": fold, "seed": seed,
                        **{f"p{c}": sel["probs"][:, c] for c in range(K)}, "pred": sel["probs"].argmax(1)})
    if "cluster_id" in df: oof["cluster_id"] = df.cluster_id.values[va]
    if ordinal: oof["pred_coral"] = sel["cor"]
    oof.to_csv(rd / "oof.csv", index=False)
    res = dict(compute_metrics(y_va, sel["probs"]), epoch=sel["ep"], seconds=time.time() - t0)
    json.dump(res, open(rd / "metrics.json", "w"), indent=1)
    del fwd, net, opt; torch.cuda.empty_cache()


def summarise(exp_dir, folds, seeds):
    rows, pooled = [], []
    for s in seeds:
        fo = [pd.read_csv(exp_dir / f"seed{s}/fold{f}/oof.csv") for f in folds if (exp_dir / f"seed{s}/fold{f}/oof.csv").exists()]
        if not fo: continue
        o = pd.concat(fo); o.to_csv(exp_dir / f"oof_seed{s}.csv", index=False)
        for f, d in zip(sorted(o.fold.unique()), fo):
            rows.append(dict(seed=s, fold=f, **compute_metrics(d.label.values, d[[f"p{c}" for c in range(K)]].values)))
        pooled.append(dict(seed=s, n_folds=len(fo), **compute_metrics(o.label.values, o[[f"p{c}" for c in range(K)]].values)))
    if not rows: return
    pf = pd.DataFrame(rows); pf.to_csv(exp_dir / "per_fold_metrics.csv", index=False)
    pl = pd.DataFrame(pooled); pl.to_csv(exp_dir / "pooled_oof_metrics.csv", index=False)
    cols = ["qwk", "macro_f1", "auc", "ece"]
    print("\nfold-level mean ± std (all seeds x folds):")
    for c in cols: print(f"  {c:9s} {pf[c].mean():.4f} ± {pf[c].std():.4f}")
    print("pooled-OOF per seed:\n", pl.round(4).to_string(index=False))


def main():
    a = get_args()
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    df = load_folds(a.csv, tuple(a.datasets) if a.datasets else None)
    if a.limit: df = df.groupby("fold", group_keys=False).apply(lambda d: d.head(max(1, a.limit // 5))).reset_index(drop=True)
    name = a.name or "_".join([a.model] + ([a.fusion] if a.model == "dscaof" else []) + [a.loss, a.preproc, str(a.img_size)])
    exp_dir = Path(a.out) / name; exp_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(exp_dir / "config.json", "w"), indent=1)
    print(f"[exp] {name}: {len(df)} images, folds {sorted(df.fold.unique())}, label counts {np.bincount(df.label)}")
    images = build_cache(df, a.img_size, a.preproc, a.cache_dir)
    norm = GpuNormalize(dev)
    for seed in a.seeds:
        for fold in a.folds:
            run_fold(a, df, images, seed, fold, exp_dir, dev, norm)
    summarise(exp_dir, a.folds, a.seeds)


if __name__ == "__main__":
    main()
