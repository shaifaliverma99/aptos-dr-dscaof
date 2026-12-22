#!/usr/bin/env python
"""ONNX export + FP16 / INT8 quantization + CPU edge benchmark of the best DS-CAOF fold checkpoint.

  python 06_edge_quantization.py --runs runs --csv aptos_clean_folds.csv [--static-int8] [--threads 4]

Variants: fp32, fp16, int8_dynamic (MatMul/Gemm weights), [int8_static (QDQ, calibrated on TRAINING-fold images)].
Output: stats/quantization_benchmark.csv + a Markdown table on stdout.

Honest-benchmark notes (also printed at the end):
 * FLOPs/MACs and parameter count are those of the FP32 graph; quantization changes bit-width, not op count.
 * ORT *dynamic* INT8 only quantizes MatMul/Gemm (attention/linear layers); convolutions stay FP32 because
   ConvInteger is poorly supported on CPU. Use --static-int8 (QDQ) to quantize convolutions too.
 * FP16 on a CPU is emulated through casts and is usually SLOWER than FP32; it mainly shrinks the file.
 * Latency and peak RSS are measured in a fresh subprocess per variant (batch 1, CPU EP, --threads threads).
   Peak RSS includes the onnxruntime runtime itself (a fixed overhead of ~100-200 MB).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32) * 255, np.array([0.229, 0.224, 0.225], np.float32) * 255


def to_input(u8: np.ndarray) -> np.ndarray:  # (N,H,W,3) uint8 -> (N,3,H,W) float32, same normalisation as training
    return np.ascontiguousarray(((u8.astype(np.float32) - MEAN) / STD).transpose(0, 3, 1, 2))


def make_session(path, threads):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def peak_rss_mb():
    """VmHWM of THIS process (resets at exec; ru_maxrss would inherit the parent's pre-exec peak)."""
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"): return int(line.split()[1]) / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def worker(a):
    """Subprocess: latency (ms/image) + peak RSS for one ONNX file."""
    sess = make_session(a._worker, a.threads)
    shp = sess.get_inputs()[0].shape; x = np.random.default_rng(0).standard_normal((1, 3, a.img, a.img)).astype(np.float32)
    name = sess.get_inputs()[0].name
    for _ in range(a.warmup): sess.run(None, {name: x})
    t = []
    for _ in range(a.n_runs):
        t0 = time.perf_counter(); sess.run(None, {name: x}); t.append((time.perf_counter() - t0) * 1e3)
    print(json.dumps(dict(lat_mean=float(np.mean(t)), lat_std=float(np.std(t, ddof=1)),
                          peak_rss_mb=peak_rss_mb())))


def bench(path, a):
    cmd = [sys.executable, __file__, "--_worker", str(path), "--threads", str(a.threads), "--n-runs", str(a.n_runs),
           "--warmup", str(a.warmup), "--img", str(a.img)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
    if r.returncode: raise RuntimeError(r.stderr[-500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def count_flops(model, img):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad(): model(torch.randn(1, 3, img, img))
    return fc.get_total_flops() / 2 / 1e9  # GMACs (conv/matmul/attention only)


def export_onnx(model, path, img, opset, dynamic):
    import torch
    dummy = torch.randn(1, 3, img, img)
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=opset, do_constant_folding=True)
    if dynamic: kw["dynamic_axes"] = {"input": {0: "batch"}, "logits": {0: "batch"}}
    with torch.no_grad(): torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)


def to_fp16(src, dst):
    import onnx
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError:
        from onnxconverter_common.float16 import convert_float_to_float16
    onnx.save(convert_float_to_float16(onnx.load(str(src)), keep_io_types=True), str(dst))


def to_int8_dynamic(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])


def to_int8_static(src, dst, calib: np.ndarray):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class R(CalibrationDataReader):
        def __init__(s): s.it = iter(calib)
        def get_next(s):
            x = next(s.it, None); return None if x is None else {"input": x[None]}
    quantize_static(str(src), str(dst), R(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, per_channel=True)


def evaluate(path, images, idx, y, a):
    from src.metrics import compute_metrics
    sess = make_session(path, a.threads); name = sess.get_inputs()[0].name; K = 5; lg = []
    for i in idx: lg.append(sess.run(None, {name: to_input(np.asarray(images[i])[None])})[0][0])
    lg = np.stack(lg); e = np.exp(lg[:, :K] - lg[:, :K].max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
    m = compute_metrics(y, p); return m, lg


def md_table(df):
    cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--exp", default="dscaof_cross_attn_hybrid_ben_512")
    ap.add_argument("--csv", default=None); ap.add_argument("--cache-dir", default="cache"); ap.add_argument("--out", default="stats")
    ap.add_argument("--seed", type=int); ap.add_argument("--fold", type=int); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--opset", type=int, default=17); ap.add_argument("--dynamic-batch", action="store_true")
    ap.add_argument("--static-int8", action="store_true"); ap.add_argument("--calib-n", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--n-runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--eval-limit", type=int, default=0, help="0 = whole validation fold")
    ap.add_argument("--idrid-csv", default=None); ap.add_argument("--idrid-overlap", default=None)
    ap.add_argument("--verify-n", type=int, default=8); ap.add_argument("--img", type=int, default=None)
    ap.add_argument("--_worker", default=None)
    a = ap.parse_args()
    if a._worker: return worker(a)

    import torch
    from src.ckpt import list_ckpts, load_cfg, load_idrid, load_model
    from src.dataset import build_cache, load_folds
    ed = Path(a.runs) / a.exp; cfg = load_cfg(ed)
    if a.ckpt: seed, fold, path = a.seed, a.fold, Path(a.ckpt)
    else:
        ck = list_ckpts(ed)
        seed, fold, path, q = (next(c for c in ck if c[0] == a.seed and c[1] == a.fold) if a.seed is not None and a.fold is not None
                               else max(ck, key=lambda c: np.nan_to_num(c[3], nan=-9)))
        print(f"[ckpt] seed{seed} fold{fold} {path} (held-out QWK {q:.4f})")
    a.img = cfg["img_size"]
    out = Path(a.out); work = out / "onnx"; work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    model = load_model(cfg, path, "cpu").float().eval()   # state_dict was saved from the un-compiled module
    params = sum(p.numel() for p in model.parameters()) / 1e6
    gmacs = count_flops(model, a.img)

    df = load_folds(a.csv or cfg["csv"], tuple(cfg["datasets"]) if cfg["datasets"] else None)
    images = build_cache(df, a.img, cfg["preproc"], a.cache_dir)
    va = np.flatnonzero(df.fold.values == fold); tr = np.flatnonzero(df.fold.values != fold)
    rng = np.random.default_rng(0)
    if a.eval_limit and a.eval_limit < len(va): va = np.sort(rng.choice(va, a.eval_limit, replace=False))
    yv = df.label.values[va]

    paths = {"fp32": work / "dscaof_fp32.onnx"}
    export_onnx(model, paths["fp32"], a.img, a.opset, a.dynamic_batch)
    # ---- numerical consistency PyTorch vs ONNX-FP32
    xs = to_input(np.stack([np.asarray(images[i]) for i in va[:a.verify_n]]))
    with torch.no_grad(): ref = torch.cat([model(torch.from_numpy(x[None])) for x in xs]).numpy()
    sess = make_session(paths["fp32"], a.threads); got = np.concatenate([sess.run(None, {"input": x[None]})[0] for x in xs])
    cos = float(np.mean((ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))))
    print(f"[verify] torch vs ONNX-FP32 on {len(xs)} images: max|diff| = {np.abs(ref - got).max():.2e}, cosine = {cos:.8f}")

    failures = {}
    for name, fn in (("fp16", lambda: to_fp16(paths["fp32"], work / "dscaof_fp16.onnx")),
                     ("int8_dynamic", lambda: to_int8_dynamic(paths["fp32"], work / "dscaof_int8_dynamic.onnx")),
                     *((("int8_static", lambda: to_int8_static(paths["fp32"], work / "dscaof_int8_static.onnx",
                         to_input(np.stack([np.asarray(images[i]) for i in rng.choice(tr, min(a.calib_n, len(tr)), replace=False)])))),)
                       if a.static_int8 else ())):
        try:
            fn(); paths[name] = work / f"dscaof_{name}.onnx"
        except Exception as e:
            failures[name] = repr(e)[:200]; print(f"[warn] {name} failed: {failures[name]}")

    idr = None
    if a.idrid_csv:
        idr = load_idrid(a.idrid_csv, a.idrid_overlap); iimg = build_cache(idr, a.img, cfg["preproc"], a.cache_dir)
    rows, base = [], {}
    for name, p in paths.items():
        print(f"[bench] {name} ...", flush=True)
        r = dict(variant=name, size_mb=round(p.stat().st_size / 1e6, 1), params_M=round(params, 2), GMACs=round(gmacs, 1))
        try:
            b = bench(p, a)
            r.update(latency_ms=f"{b['lat_mean']:.1f} ± {b['lat_std']:.1f}", peak_ram_mb=round(b["peak_rss_mb"]))
        except Exception as e:
            r.update(latency_ms="fail", peak_ram_mb=np.nan); print("  latency failed:", repr(e)[:200])
        m, lg = evaluate(p, images, va, yv, a)
        if name == "fp32": base = dict(m)
        r.update(qwk=round(m["qwk"], 4), macro_f1=round(m["macro_f1"], 4), qwk_drop=round(base["qwk"] - m["qwk"], 4),
                 max_logit_diff_vs_fp32=round(float(np.abs(lg - (base_lg if name != "fp32" else lg)).max()), 4) if name != "fp32" else 0.0)
        if name == "fp32": base_lg = lg
        if idr is not None:
            mi, _ = evaluate(p, iimg, np.arange(len(idr)), idr.label.values, a)
            if name == "fp32": base["idq"] = mi["qwk"]
            r.update(idrid_qwk=round(mi["qwk"], 4), idrid_qwk_drop=round(base["idq"] - mi["qwk"], 4))
        rows.append(r)
    R = pd.DataFrame(rows); R.insert(0, "checkpoint", f"seed{seed}_fold{fold}"); R["n_eval"] = len(va)
    R.to_csv(out / "quantization_benchmark.csv", index=False)
    print(f"\n### Edge benchmark (CPU EP, batch 1, {a.threads} threads, {a.n_runs} timed runs after {a.warmup} warm-up; "
          f"accuracy on {len(va)} held-out images of fold {fold})\n")
    print(md_table(R.drop(columns=["checkpoint", "n_eval"])))
    for k, v in failures.items(): print(f"\n(variant {k} unavailable: {v})")
    print("\nNotes: GMACs/params are for the FP32 graph (conv/matmul/attention ops only). Dynamic INT8 quantizes MatMul/Gemm only; "
          "FP16 on CPU is emulated. A QWK drop within the bootstrap noise of the fold is not evidence of degradation or of its absence.")


if __name__ == "__main__":
    main()
