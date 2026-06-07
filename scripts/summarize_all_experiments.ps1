$ErrorActionPreference = "Stop"

$Python = "C:\Users\xiaoshui\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

& $Python -m src.analysis.summarize_experiments --input results/mf_baseline_raw.csv --output results/mf_baseline_summary.csv
& $Python -m src.analysis.summarize_experiments --input results/ablation_raw.csv --output results/ablation_summary.csv
& $Python -m src.analysis.summarize_experiments --input results/sensitivity_raw.csv --output results/sensitivity_summary.csv
