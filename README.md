# APTOS DR grading: baselines + DS-CAOF
    pip install -r requirements.txt
    CSV=/path/aptos_clean_folds.csv bash scripts/run_baselines.sh
    CSV=/path/aptos_clean_folds.csv bash scripts/run_dscaof.sh
Debug: `python train.py --epochs 2 --folds 0 --seeds 42 --no-compile --limit 200`.
Outputs: runs/<exp>/seed*/fold*/{oof.csv,curve.csv,metrics.json,last.pt}, runs/<exp>/{oof_seed*.csv,per_fold_metrics.csv,pooled_oof_metrics.csv}.

## Stage 05/06 (external validation, XAI, edge)
    python 05_xai_and_external_val.py --runs runs --idrid-csv idrid_manifest.csv --idrid-overlap idrid_vs_aptos_overlap.csv
    python 06_edge_quantization.py --runs runs --static-int8
    python 04_ablation_and_stats.py --runs runs --ref dscaof_cross_attn_hybrid_ben_512
Dry run without real data: `python scripts/make_synthetic.py --out synth`, then train tiny models with `train.py --no-pretrained --img-size 256`.
