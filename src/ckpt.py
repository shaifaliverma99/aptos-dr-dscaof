"""Load trained fold checkpoints + batched inference on cached uint8 images (shared by 05 and 06)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.losses import head_dim
from src.models import build_model

K = 5


def load_cfg(exp_dir) -> dict:
    return json.load(open(Path(exp_dir) / "config.json"))


def list_ckpts(exp_dir):
    """[(seed, fold, path, val_qwk)] for every finished fold (last.pt preferred, else best.pt)."""
    out = []
    for d in sorted(Path(exp_dir).glob("seed*/fold*")):
        w = next((d / n for n in ("last.pt", "best.pt") if (d / n).exists()), None)
        if w is None: continue
        q = json.load(open(d / "metrics.json"))["qwk"] if (d / "metrics.json").exists() else float("nan")
        out.append((int(d.parent.name[4:]), int(d.name[4:]), w, q))
    return out


def build_from_cfg(cfg: dict, pretrained=False):
    return build_model(cfg["model"], head_dim(cfg["loss"], K), cfg["img_size"], cfg["fusion"], pretrained, cfg["local"])


def load_model(cfg: dict, path, device="cuda"):
    m = build_from_cfg(cfg)
    m.load_state_dict(torch.load(path, map_location="cpu"))  # saved from the un-compiled module: clean keys
    return m.to(device).eval().to(memory_format=torch.channels_last)


@torch.no_grad()
def predict_logits(model, images, idx, norm, device="cuda", bs=64):
    out = []
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(np.stack([np.asarray(images[j]) for j in idx[i:i + bs]])).permute(0, 3, 1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(norm(x.to(device))).float().cpu())
    return torch.cat(out)


def probs_from_logits(lg: torch.Tensor) -> np.ndarray:
    return torch.softmax(lg[:, :K], -1).numpy()


def load_idrid(csv, overlap_csv=None) -> pd.DataFrame:
    """IDRiD manifest minus any image flagged as a near-duplicate of an APTOS image."""
    df = pd.read_csv(csv)
    if "keep" in df: df = df[df["keep"].astype(str).str.lower().isin(["true", "1"])]
    if overlap_csv and Path(overlap_csv).exists():
        bad = set(pd.read_csv(overlap_csv)["idrid_id"])
        print(f"[idrid] dropping {df.image_id.isin(bad).sum()} images that overlap APTOS")
        df = df[~df.image_id.isin(bad)]
    return df.reset_index(drop=True)
