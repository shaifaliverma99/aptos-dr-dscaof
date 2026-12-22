"""Shared dataset: leakage-free folds, cached preprocessing, train-only augmentation, MixUp/CutMix.

The CSV (aptos_clean_folds.csv) must have columns: image_id, path, label, keep, fold
(optional: dataset, cluster_id). Rows with keep == False are dropped; `fold` was assigned
at the duplicate-cluster level upstream, so no near-duplicate crosses a train/val boundary.
"""
from __future__ import annotations

import hashlib
import os
import random
from multiprocessing import Pool
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(1)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- preprocessing
def crop_border(img: np.ndarray, thr: int = 7) -> np.ndarray:
    """Crop the black border around the fundus disc."""
    mask = img.max(axis=2) > thr
    if mask.sum() < 0.05 * mask.size:  # nearly-black image: do not crop
        return img
    ys, xs = np.where(mask)
    return img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def pad_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), dtype=img.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return out


def preprocess(path: str, size: int, mode: str) -> np.ndarray:
    """Decode -> border crop -> pad to square -> resize -> {ben | clahe | none}. Returns RGB uint8."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(pad_square(crop_border(img)), (size, size), interpolation=cv2.INTER_AREA)
    if mode == "ben":  # Ben Graham: subtract local mean colour
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=size / 30)
        img = cv2.addWeighted(img, 4, blur, -4, 128)
    elif mode == "clahe":
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    elif mode != "none":
        raise ValueError(mode)
    return img


def _pp(args):
    return preprocess(*args)


def build_cache(df: pd.DataFrame, size: int, mode: str, cache_dir: str, workers: int = 16) -> np.ndarray:
    """Decode + preprocess every image once; reuse across folds/seeds/models. Returns a read-only memmap."""
    key = hashlib.md5("|".join(df.image_id.astype(str)).encode()).hexdigest()[:8]
    f = Path(cache_dir) / f"{mode}_{size}_{len(df)}_{key}.npy"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        print(f"[cache] building {f.name} ({len(df)} images)", flush=True)
        with Pool(workers) as p:
            arr = np.stack(p.map(_pp, [(pth, size, mode) for pth in df.path], chunksize=16))
        tmp = f.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, f)
    return np.load(f, mmap_mode="r")


# ----------------------------------------------------------------------------- data / folds
def load_folds(csv: str, datasets: tuple[str, ...] | None = ("aptos",)) -> pd.DataFrame:
    df = pd.read_csv(csv)
    df = df[df["keep"].astype(str).str.lower().isin(["true", "1"])]
    if datasets and "dataset" in df.columns:
        df = df[df["dataset"].isin(datasets)]
    df = df.reset_index(drop=True)
    assert df.fold.notna().all(), "unassigned folds"
    df["fold"] = df.fold.astype(int)
    return df


def class_weights(labels: np.ndarray, n_classes: int = 5) -> torch.Tensor:
    """Inverse-frequency weights computed on the TRAINING split only, normalised to mean 1."""
    cnt = np.bincount(labels, minlength=n_classes).astype(np.float64)
    w = np.where(cnt > 0, cnt.sum() / (n_classes * np.maximum(cnt, 1)), 0.0)
    return torch.tensor(w / w[w > 0].mean(), dtype=torch.float32)


# ----------------------------------------------------------------------------- augmentation
def train_transform() -> A.Compose:
    """Geometric + mild photometric only. No hue/saturation jitter (exudate/haemorrhage colour is diagnostic)."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-180, 180), p=0.9),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
    ])


class FundusDataset(Dataset):
    def __init__(self, images: np.ndarray, idx: np.ndarray, labels: np.ndarray, train: bool):
        self.images, self.idx, self.labels = images, idx, labels
        self.tf = train_transform() if train else None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img = np.asarray(self.images[self.idx[i]])
        if self.tf is not None:
            img = self.tf(image=img)["image"]
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1), int(self.labels[i]), int(self.idx[i])


def _worker_init(_):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)
    ds = torch.utils.data.get_worker_info().dataset
    if ds.tf is not None and hasattr(ds.tf, "set_random_seed"):  # albumentations>=2 keeps its own RNG
        ds.tf.set_random_seed(s)


def make_loaders(df, images, fold, batch_size, num_workers, seed):
    tr = np.flatnonzero(df.fold.values != fold)
    va = np.flatnonzero(df.fold.values == fold)
    y = df.label.values
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0,
              worker_init_fn=_worker_init, prefetch_factor=4 if num_workers > 0 else None)
    tl = DataLoader(FundusDataset(images, tr, y[tr], True), batch_size=batch_size, shuffle=True,
                    drop_last=True, generator=g, **kw)
    vl = DataLoader(FundusDataset(images, va, y[va], False), batch_size=batch_size * 2, shuffle=False, **kw)
    return tl, vl, tr, va


# ----------------------------------------------------------------------------- GPU-side normalisation & mixing
class GpuNormalize:
    def __init__(self, device):
        self.m = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1) * 255
        self.s = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1) * 255

    def __call__(self, x_uint8):
        return ((x_uint8.float() - self.m) / self.s).contiguous(memory_format=torch.channels_last)


def mix_batch(x, y, mode: str, alpha: float):
    """MixUp / CutMix on a GPU batch. Returns x, y_a, y_b, lam; loss = lam*L(y_a) + (1-lam)*L(y_b)."""
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    if mode == "cutmix":
        H, W = x.shape[-2:]
        r = np.sqrt(1 - lam)
        ch, cw = int(H * r), int(W * r)
        cy, cx = np.random.randint(H), np.random.randint(W)
        y1, y2 = np.clip(cy - ch // 2, 0, H), np.clip(cy + ch // 2, 0, H)
        x1, x2 = np.clip(cx - cw // 2, 0, W), np.clip(cx + cw // 2, 0, W)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    else:
        x = lam * x + (1 - lam) * x[perm]
    return x, y, y[perm], lam
