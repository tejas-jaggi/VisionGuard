# Evaluation stage

Computes every reported number from one reliability run (contract 2) joined to its scored inference run (contract 1) on (`inference_run_id`, `image_id`): thresholds, metrics, the primary comparisons, the prevalence curve, and the tables and figures for the report.

> **Status: scaffold.** The modules define their interfaces; their functions raise `NotImplementedError` until they are implemented.

| File | What it does |
|---|---|
| `data.py` | Reads and joins the two runs after both pass their validators; marks each prediction correct or wrong and puts each photo in one group: known, grocery-unfamiliar or out-of-domain |
| `metrics.py` | Coverage, selective risk and accuracy, the risk–coverage curve, AURC, error-detection AUROC, known-vs-unfamiliar AUROC |
| `thresholds.py` | Chooses each method configuration's threshold τ on known development photos, applies it once to the final photos, and finds the matched-coverage threshold |
| `comparisons.py` | The three primary AURC comparisons, with approximate paired item bootstrap intervals |
| `prevalence.py` | All-photo coverage and selective accuracy as the share of unfamiliar photos varies, with bootstrap bands |
| `reporting.py` | The reporting tables and the results package, under fixed file names, each recording the runs it came from |
| `figures.py` | One image per figure: risk–coverage curves and the prevalence curve |
| `run_evaluation.py` | An evaluation run: writes the results package and `run_manifest.json` to `outputs/evaluation/<eval_run_id>/` |
| `configs/evaluation/evaluation-v1.json` | Seeds, prevalence-band settings and the mapping from unfamiliar codes to groups |

## Rules

- **Team photos only.** Diagnostic GroceryStoreDataset rows are never reported as results.
- **Thresholds come from known `team_dev` photos only.** A photo is accepted when its score ≥ τ; N photos, A accepted, E accepted errors.
  - Candidates: the distinct development scores plus +∞ (accept none), parsed at full precision from the CSV text.
  - Coverage ≥ 80% ⇔ `5*A >= 4*N`; risk ≤ 5% ⇔ `A > 0` and `20*E <= A`. Integer tests, never floating-point percentages.
  - Choose the **highest** τ that passes both; otherwise the lowest τ with `A > 0` and `20*E <= A`; otherwise accept none.
  - A tie group is always accepted or rejected whole.
  - The threshold record keeps τ, N, A, E and the branch taken.
- **τ is applied once, unchanged, to `team_final`.** With no acceptances, coverage is 0 and risk is undefined (NaN), never 0.
- **Methods are compared on known final photos.** Grocery-unfamiliar and out-of-domain photos are always reported as two separate groups. All-photo results, at the final set's actual composition, appear only alongside them. 80% coverage of known photos does not show that the 80%-of-all-photos target was met.
- **Primary comparisons** (ΔAURC on known final photos), exactly three: `lr-scores-features-v1` vs `baseline-top1-v1`, `mlp-scores-features-v1` vs `baseline-top1-v1`, `lr-scores-features-v1` vs `lr-scores-only-v1`.
  - Interval: paired item bootstrap. Physical items are resampled with all their photos, every configuration is evaluated on the same resample, and AURC is recomputed in full. 10,000 resamples, recorded seed, 95% percentile interval, labelled approximate.
  - Resamples with no errors are kept (both AURCs are 0). Each interval is reported with the known final error count, the number of items with at least one error, and the shares of resamples with no errors and with undefined AUROC.
  - No p-values: no hypothesis test has been agreed, and the bootstrap tail count is not one.
  - Results are never called "significant", "not significant" or "equivalent". When an interval contains 0, the report says "the interval includes 0".
  - Everything else is descriptive.
- **Prevalence curve:** the unfamiliar acceptance rate is computed from counts, so it stays defined when one unfamiliar group is empty. With no unfamiliar photos the curve is given at π = 0 only.
- **Every rate is shown with its count** (e.g. 160/200).
- **Provenance:** every results file records its evaluation run ID and that run's upstream run IDs; photos whose `label_kind` differs from `label_kind_at_collection` are listed.

## Results package

Written to `VG_DATA_ROOT/outputs/evaluation/<eval_run_id>/` under exactly these names (`reporting.RESULT_FILES`):

| Item | File |
|---|---|
| R1 | `fig_risk_coverage_known.png` |
| R2 | `table_aurc.csv` |
| R3 | `table_auroc.csv` |
| R4 | `table_thresholds.csv` |
| R5 | `table_literal_target.csv` |
| R6 | `fig_prevalence_sensitivity.png`, `table_prevalence_sensitivity.csv` |
| R7 | `table_matched_coverage.csv` |
| R8 | `table_label_kind_changes.csv` |

## Usage (once implemented)

```
python src/evaluation/run_evaluation.py --reliability-run <rel_run_id>
```

Tests: `tests/test_evaluation.py`.
