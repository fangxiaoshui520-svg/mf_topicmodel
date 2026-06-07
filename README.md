# Topic Regularized Recommender

This project compares MF, MF+LDA, and MF+BTM recommendation models on Amazon
review data.

## Data Policy

Raw comments are prepared at comment level. The pipeline does not concatenate
all comments from one item into a single item document. Topic models should read
`data/processed/reviews.csv`, where each row is one review.

For MF topic regularization, item-level `theta_i` is built after topic modeling
by averaging comment topic probabilities for the same `item_idx`.

Topic models are trained only on reviews whose `review_id` appears in
`data/processed/train.csv`. This avoids leaking validation or test review text
into the recommendation model.

## Prepared Files

- `data/processed/ratings.csv`: interaction table for recommendation.
- `data/processed/reviews.csv`: comment-level text table for LDA and BTM.
- `data/processed/train.csv`, `valid.csv`, `test.csv`: user-time splits.
- `data/processed/valid_warm.csv`, `test_warm.csv`: warm-start evaluation splits.
- `data/processed/item_topic_index.csv`: item indices and comment counts.
- `data/processed/user_mapping.csv`, `item_mapping.csv`: ID mappings.

## Run Data Preparation

```powershell
Copy-Item ..\All_Beauty_5.json data\raw\reviews.json
.\scripts\run_preprocess.ps1
```

The default preprocessing applies iterative 5-core filtering after dropping
empty comment text.

## Topic Models

LDA uses `tomotopy`. BTM uses the `bitermplus.BTMClassifier`
sklearn-compatible API. The project does not use sklearn's LDA as the BTM
implementation, and it does not include a hand-written collapsed Gibbs LDA or
BTM fallback. If these dependencies are missing, install them first:

```powershell
python -m pip install tomotopy bitermplus
```

On Windows with Python 3.12, `bitermplus` may require Microsoft C++ Build
Tools if no compatible wheel is available. In that case, install the build
tools or provide a compatible wheel. The BTM module requires
`bitermplus.BTMClassifier`; it intentionally rejects older/traditional
`bitermplus` APIs.

### Colab BTM Workflow

If local `bitermplus` installation fails because Windows has no C++ Build Tools
or compatible wheel, generate the BTM topic artifacts in Colab and bring them
back to this project.

Prepare files for upload:

```powershell
.\scripts\prepare_colab_btm_upload.ps1
```

This creates:

- `colab_upload/reviews.csv`
- `colab_upload/train.csv`
- `colab_upload/item_mapping.csv`
- `colab_btm_input.zip`

Open `notebooks/colab_btm_generator.ipynb` in Google Colab, upload the three CSV
files, run all cells, and download:

- `btm_comment_topic.csv`
- `btm_item_topic.npy`
- `btm_topic_words.json`

Place those files in:

```text
data/topic_features/
```

Validate the returned files and run MF+BTM:

```powershell
.\scripts\run_mf_btm.ps1
```

The validator checks that BTM comment topics contain exactly the train
`review_id` values, that `btm_item_topic.npy` has shape `(num_items,
num_topics)`, and that all topic probability rows sum to 1.

Run comment-level topic modeling:

```powershell
.\scripts\run_topics.ps1 -NumTopics 20 -Iterations 200
```

Outputs:

- `data/topic_features/lda_comment_topic.csv`
- `data/topic_features/btm_comment_topic.csv`
- `data/topic_features/lda_item_topic.npy`
- `data/topic_features/btm_item_topic.npy`
- `data/topic_features/lda_topic_words.json`
- `data/topic_features/btm_topic_words.json`

## ALS / Ridge MF

The recommender uses ALS / Ridge subproblem solving as the main training method,
not per-sample SGD. The prediction function is:

```text
r_hat_ui = mu + b_u + b_i + p_u^T q_i
```

For MF + Topic Regularization, the item-vector update is:

```text
q_i = solve(P_i^T P_i + (lambda_q + lambda_topic) I,
            P_i^T y_i + lambda_topic * theta_i)
```

This directly treats the item topic vector `theta_i` as a semantic prior for
the item latent vector `q_i`.

Run all experiments:

```powershell
.\scripts\run_all_experiments.ps1
```

The sampled result table is written to `results/metrics.csv`.

## Top-K Evaluation Strategy

Top-K metrics support two candidate-set strategies through the `evaluation`
section of each config:

- `strategy: fixed_negative_sampling` with integer `num_negative`: sample a
  fixed number of non-interacted negative items for each test user.
- `strategy: all_candidate` with `num_negative: all`: rank the positive test
  items against all unobserved items for the same user.

Fixed negative sampling uses `negative_seed + user_idx`, so the sampled
candidate set is reproducible and shared by all models using the same config.
If the requested negative count is larger than the available negatives, all
available negatives are used.

For the current small dataset, run all-candidate experiments with:

```powershell
.\scripts\run_all_candidate_experiments.ps1
```

These results are written to `results/metrics_all_candidate.csv`. The sampled
table remains in `results/metrics.csv`. Do not compare absolute Top-K values
across these two tables; compare MF, MF+LDA, and MF+BTM only within the same
candidate strategy.

For larger datasets, use the templates under `configs/large_sampled/` and write
results to `results/metrics_large_sampled.csv`. The default large-data template
uses `num_negative: 99` and `negative_seed: 42`; if the item universe is still
computationally affordable, all-candidate evaluation can be reported as a
robustness check.

## Ablation, Sensitivity, and Stability Experiments

Generate the full experiment grid:

```powershell
python scripts\generate_experiment_grid.py --root .
```

This writes:

- `results/experiment_manifest.csv`: 144 recommender experiment rows.
- `results/topic_jobs.csv`: 24 unique topic-model jobs.
- `configs/generated/`: one config file for each recommender run.

The grid covers:

- Ablation: `lambda_topic` in `{0, 0.05}` with `K = 20`.
- Sensitivity: `K` in `{5, 10, 15, 20}` and `lambda_topic` in
  `{0.001, 0.01, 0.05, 0.1, 0.5}`.
- Stability: `seed` in `{42, 2024, 2026}` with mean/std aggregation.

Run LDA topic jobs:

```powershell
python scripts\run_topic_jobs.py --jobs results\topic_jobs.csv --topic-model LDA --iterations 200
```

Run completed recommender grids:

```powershell
python scripts\run_experiment_manifest.py --manifest results\experiment_manifest.csv --experiment-type mf_baseline
python scripts\run_experiment_manifest.py --manifest results\experiment_manifest.csv --experiment-type ablation --topic-model LDA
python scripts\run_experiment_manifest.py --manifest results\experiment_manifest.csv --experiment-type sensitivity --topic-model LDA
```

Summarize mean/std across seeds:

```powershell
python -m src.analysis.summarize_experiments --input results\mf_baseline_raw.csv --output results\mf_baseline_summary.csv
python -m src.analysis.summarize_experiments --input results\ablation_raw.csv --output results\ablation_summary.csv
python -m src.analysis.summarize_experiments --input results\sensitivity_raw.csv --output results\sensitivity_summary.csv
```

BTM grid jobs require `bitermplus.BTMClassifier`. On Windows Python 3.12,
`bitermplus` may fail to install without Microsoft C++ Build Tools. In that
case, use the Colab BTM workflow and generate one artifact set for each row in
`results/topic_jobs.csv` where `topic_model = BTM`; the expected filenames are
listed in that CSV.

## Topic Quality and Explanation Experiments

Topic quality is evaluated from the train-review corpus only. This keeps the
topic interpretability analysis aligned with topic-model training and avoids
validation/test text leakage. The automatic metrics are:

- UMass coherence: internal word co-occurrence coherence over train reviews.
- Topic diversity / unique top-word ratio: the proportion of non-repeated top
  words across topics.
- Mean pairwise Jaccard: overlap between topic top-word sets.
- Empty or duplicate topic count: topics with no words or repeated top-word
  sets.

Run topic quality evaluation:

```powershell
python -m src.analysis.topic_quality --topic-dir data/topic_features/grid --output results/topic_quality.csv
```

This writes `results/topic_quality.csv` and
`results/topic_quality_summary.csv`.

Generate topic-based recommendation explanations:

```powershell
python -m src.analysis.topic_explanations --config configs/all_candidate/mf_lda_all.yaml --output results/topic_explanations_lda.csv --top-users 10 --top-items 5
python -m src.analysis.topic_explanations --config configs/all_candidate/mf_btm_all.yaml --output results/topic_explanations_btm.csv --top-users 10 --top-items 5
```

The CSV files contain hit-positive recommendation examples with user topic
profiles, item topic profiles, shared topic words, predicted scores, and a
Chinese explanation sentence. The Markdown file
`results/topic_explanation_cases.md` stores representative qualitative cases,
including one low-similarity or missed case when available. These explanations
are semantic transparency evidence, not causal proof of user satisfaction.

Link topic quality to downstream recommendation performance:

```powershell
python -m src.analysis.topic_quality_recommendation_link --quality results/topic_quality_summary.csv --recommendation results/sensitivity_summary.csv --output results/topic_quality_recommendation_link.csv
```

For the thesis, report LDA vs BTM coherence/diversity by `K`, the best
recommendation result per `topic_model + K`, and selected explanation cases.
