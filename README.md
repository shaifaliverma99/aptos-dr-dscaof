# APTOS DR grading: baselines + DS-CAOF
    pip install -r requirements.txt
    CSV=/path/aptos_clean_folds.csv bash scripts/run_baselines.sh
    CSV=/path/aptos_clean_folds.csv bash scripts/run_dscaof.sh
Debug: `python train.py --epochs 2 --folds 0 --seeds 42 --no-compile --limit 200`.
Outputs: runs/<exp>/seed*/fold*/{oof.csv,curve.csv,metrics.json,last.pt}, runs/<exp>/{oof_seed*.csv,per_fold_metrics.csv,pooled_oof_metrics.csv}.
