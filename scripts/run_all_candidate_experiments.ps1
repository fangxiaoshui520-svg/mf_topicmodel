$ErrorActionPreference = "Stop"

$Python = "C:\Users\xiaoshui\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

& $Python -m src.recommender.train --config configs/all_candidate/mf_all.yaml --output results/metrics_all_candidate.csv
& $Python -m src.recommender.train --config configs/all_candidate/mf_lda_all.yaml --output results/metrics_all_candidate.csv
& $Python -m src.topic_model.validate_btm_outputs --num-topics 20
& $Python -m src.recommender.train --config configs/all_candidate/mf_btm_all.yaml --output results/metrics_all_candidate.csv
