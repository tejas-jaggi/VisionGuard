# Reliability stage

Turns the classifier's outputs for one inference run (contract 1: `predictions.csv` + `arrays.npz`) into reliability scores (contract 2: `reliability_scores.csv`). A score lies in 0–1, and higher means the classifier's prediction is more likely correct, for every method.

> **Status: implemented and tested on synthetic data only.** No real run exists yet: the repository config (`configs/reliability/reliability-v1.json`) leaves the model-selection settings unset, and runs refuse to start until they are chosen. Logistic regression and the MLP need scikit-learn, which is not yet listed in `requirements.txt`; the baseline runs without it.

| File | What it does |
|---|---|
| `data.py` | Reads one inference run after it passes the contract-1 validator, joins `arrays.npz` to `predictions.csv` by `image_id`, and builds the model inputs |
| `training_table.py` | Selects the training rows and their targets, after proving that none of them was used to train the classifier |
| `methods.py` | The three methods: baseline, logistic regression and a small MLP, plus the shared stratified folds |
| `run_reliability.py` | A reliability run: scores every development and final-evaluation photo of one inference run, writes `reliability_scores.csv` and `run_manifest.json`, then checks both with the contract-2 and contract-4 validators |
| `configs/reliability/reliability-v1.json` | The method configurations a run produces, the training source and the model-selection settings |

## Method configurations

| `method_config_id` | Method | Inputs |
|---|---|---|
| `baseline-top1-v1` | baseline | `top1_prob`, copied unchanged |
| `lr-scores-features-v1` | logistic regression | softmax vector + image features |
| `mlp-scores-features-v1` | MLP | softmax vector + image features |
| `lr-scores-only-v1` | logistic regression | softmax vector only (input ablation) |

All four come from one run, so every trained configuration sees the same training rows, folds and seeds.

## Rules

- **Training rows:** `gsd_test` rows with `in_classifier_training=false` and `label_kind=known`. A selected row marked `in_classifier_training=true` stops the run (exit 1). So does any classifier run that fails the classifier's own checker, `classifier.provenance.load_classifier_run`: status not ok, a missing, malformed or inconsistent `training_set` (`training_set.splits` is the canonical training-split list and may name only `gsd_train`/`gsd_val`), a selection set naming `gsd_test`, or an image list or output whose hash has changed. A training row whose image is in the classifier's training or selection image list also stops the run.
- **Same classifier:** the training rows and the scored photos must come from the same classifier run and category list.
- **Target:** 1 if `pred_label == true_label`, else 0.
- **Inputs:** the complete softmax vector of the row's `logits` (category-list order), optionally followed by its `features`. No derived scores such as top-1 probability, margin or entropy.
- **Selection inside the training rows only:** standardisation, regularisation, cross-validation (stratified on the target), early stopping and hyperparameter choice. One fold assignment is made once and shared by every trained configuration; the selected pipeline is then refitted on all training rows. Labels of `team_dev` and `team_final` photos are never read.
- **Baseline exactness:** the baseline score is the `top1_prob` text copied unchanged; the contract-2 validator compares the two exactly.
- **Output:** exactly one score per (`image_id`, `method`, `method_config_id`) for every `team_dev` and `team_final` photo of the scored run, with `diagnostic=false`.
- **No unset values:** the run refuses to start while any value in its config is `null`. The repository config holds the PV-7 values approved on 2026-12-06.
- **MLP iterations:** `training_summary.json` records `selected_n_iter`, the epochs the selected MLP ran when refitted on all training rows.
- **Known limitation: cross-validation is row-based, not grouped by physical item** (approved 2026-12-07). The `gsd_test` training rows carry no physical-item identifier (contract 1 requires `physical_item_id` to be blank on GSD rows), and no grouping is inferred from classes, file names or images. So several GSD photos of one physical object can fall in different folds. The MLP's early stopping (scikit-learn, `validation_fraction`) also splits rows, so photos of one object can fall on both sides of its internal split. Cross-validation and early-stopping scores may therefore be optimistic, which can affect the selected settings and `selected_n_iter`. `training_summary.json` records this (`folds.unit`, `folds.grouped_by_physical_item: false`, `folds.note`, and `early_stopping_validation` for each MLP configuration with early stopping). It does not affect evaluation on team photos, whose paired bootstrap resamples physical items (A-21).

A note on the scores-only input: a linear model of the class-ordered softmax vector cannot express the size of the top probability. With two classes, for example, the top probability is `max(p, 1 − p)`, which no linear function of `p` follows. So `lr-scores-only-v1` can use only *which* classes carry the probability mass, not *how concentrated* it is. The MLP has no such limit.

## Run config keys

| Key | Meaning |
|---|---|
| `reliability_train_source` | Where the training rows come from. Only `gsd_test` is implemented |
| `methods` | The method configurations above |
| `cross_validation.n_folds`, `cross_validation.selection_metric` | Number of stratified folds over the training rows; the scikit-learn scorer that selects hyperparameters |
| `lr.estimator`, `mlp.estimator` | Fixed settings passed to scikit-learn's `LogisticRegression` / `MLPClassifier`. `random_state` is not allowed here: seeds come from `seeds` |
| `lr.search_grid`, `mlp.search_grid` | Each searched setting mapped to its candidate values |
| `seeds.folds`, `seeds.lr`, `seeds.mlp` | Seeds for the fold assignment and the estimators |

## Usage

```
python src/reliability/run_reliability.py --scored-inference-run <inf_run_id> --training-inference-run <inf_run_id>
python validators/validate_c2.py "$VG_DATA_ROOT/outputs/reliability/<rel_run_id>"
python validators/validate_c4.py "$VG_DATA_ROOT/outputs/reliability/<rel_run_id>/run_manifest.json"
```

- A baseline-only config takes no `--training-inference-run`.
- `--config` and `--config-root` select another config.
- Exit code: 0 means the run was written and both validators passed; 1 means it was refused, failed or is invalid.
- A refused run writes nothing.
- A run whose written scores fail the contract-2 check is kept, with its manifest marked `failed`.

Each run folder `VG_DATA_ROOT/outputs/reliability/<rel_run_id>/` holds:

| File | Contents |
|---|---|
| `reliability_scores.csv` | Contract 2 |
| `run_manifest.json` | Contract 4, with `scored_inference_run_id`, `training_inference_run_ids` and `upstream_run_ids` (the scored run, the training run and the classifier run whose record was checked) |
| `training_summary.json` | For trained runs: how the training rows were selected, the fold assignment (count, seed, unit, `grouped_by_physical_item: false`, fingerprint), and for each configuration every candidate's cross-validation score, the selected settings and any fitting warnings |
| `models/<method_config_id>.joblib` | The fitted pipelines (standardisation + estimator) |

## Tests

`tests/test_reliability.py` uses synthetic runs from `tests/synthetic_runs.py` and the interface gate's `C1-CLEAN` case. It covers:

- **The stage's acceptance criteria:** provenance, leakage refusal, exclusion of out-of-list rows, baseline exactness, a planted signal (with a no-signal control), and validator-clean output.
- **The join by `image_id`:** arrays are joined by ID, not by row order.
- **Input widths:** both input sets have the expected number of columns.
- **Refusals:** unset or invalid configs, invalid inputs, and runs from different classifiers are all refused.
- **Training controls:** both input sets share the same rows, folds, seed and grid.
- **Reproducibility:** saved models reproduce the scores, and reruns are identical.
- **Label isolation:** changing team labels changes no score.
