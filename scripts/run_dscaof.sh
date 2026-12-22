#!/usr/bin/env bash
# Proposed model + ablation grid (fusion x loss), 3 seeds x 5 folds each.
set -euo pipefail
CSV=${CSV:-aptos_clean_folds.csv}
for fusion in cross_attn concat cross_g2l cross_l2g; do
  python train.py --csv "$CSV" --model dscaof --fusion $fusion --loss hybrid "$@"
done
python train.py --csv "$CSV" --model dscaof --fusion cross_attn --loss ce "$@"
python train.py --csv "$CSV" --model dscaof --fusion concat     --loss ce "$@"
