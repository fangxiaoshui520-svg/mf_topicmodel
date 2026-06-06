$ErrorActionPreference = "Stop"

$Python = "C:\Users\xiaoshui\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

& $Python -m src.recommender.train --config configs/large_sampled/mf_large_sampled.yaml --output results/metrics_large_sampled.csv
& $Python -m src.recommender.train --config configs/large_sampled/mf_lda_large_sampled.yaml --output results/metrics_large_sampled.csv
& $Python -m src.recommender.train --config configs/large_sampled/mf_btm_large_sampled.yaml --output results/metrics_large_sampled.csv
