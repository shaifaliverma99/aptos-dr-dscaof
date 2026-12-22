#!/usr/bin/env bash
# 3 baselines x {ce, hybrid} x 3 seeds x 5 folds. Resumable (finished folds are skipped).
# Usage: CSV=/path/aptos_clean_folds.csv bash scripts/run_baselines.sh [extra train.py flags]
set -euo pipefail
CSV=${CSV:-aptos_clean_folds.csv}
for m in resnet50 efficientnetv2_s swinv2_tiny; do
  for loss in ce hybrid; do
    python train.py --csv "$CSV" --model $m --loss $loss "$@"
  done
done
