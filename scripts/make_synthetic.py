#!/usr/bin/env python
"""Synthetic fundus-like data for dry-running the pipeline (no real data / no clinical meaning).
  python scripts/make_synthetic.py --out synth
  -> synth/folds.csv (APTOS-like, 5 stratified folds), synth/idrid.csv, synth/idrid_overlap.csv"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="synth"); ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()
o = Path(a.out); (o / "img").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def make(i, tag, lab):
    h, w = int(rng.integers(300, 500)), int(rng.integers(400, 600))
    im = np.zeros((h, w, 3), np.uint8); cv2.circle(im, (w // 2, h // 2), h // 2 - 5, (40, 90, 160), -1)
    for _ in range(lab * 6):  # more "lesions" with higher grade -> learnable toy signal
        cv2.circle(im, (int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 4, 3 * h // 4))), 4, (220, 200, 60), -1)
    p = o / "img" / f"{tag}{i}.png"; cv2.imwrite(str(p), im)
    return p


rows = [dict(image_id=f"s{i}", path=make(i, "a", i % 5), label=i % 5, dataset="aptos", keep=True,
             fold=(i // 5) % 5, cluster_id=i) for i in range(a.n)]
pd.DataFrame(rows).to_csv(o / "folds.csv", index=False)
ir = [dict(image_id=f"IDRiD_{i:03d}", path=make(i, "i", i % 5), label=i % 5, dataset="idrid") for i in range(a.n // 2)]
pd.DataFrame(ir).to_csv(o / "idrid.csv", index=False)
pd.DataFrame([dict(idrid_id="IDRiD_003", aptos_id="s3", distance=2)]).to_csv(o / "idrid_overlap.csv", index=False)
print("wrote", o)
