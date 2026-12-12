# Evaluation stage

Computes every reported number from one reliability run (contract 2) joined to its scored inference run (contract 1) on (`inference_run_id`, `image_id`): thresholds, metrics, the primary comparisons, the prevalence curve, and the tables and figures for the report.

> **Status: implemented and tested on synthetic runs only.** Config values approved on 2026-12-06 (bootstrap seed 0, band seed 1, 10,000 band resamples, level 0.95). The unfamiliar-code groups come only from `configs/collection/allowed_values.json` (read through `src/collection/strata.py`); while its code lists are empty, any unfamiliar final photo stops the run.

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
- **R3 interval:** each configuration's error-detection AUROC on known final photos gets an approximate 95% percentile interval from the same paired item resamples (same seed). A resample without both a correct and a wrong prediction has no AUROC: it is counted and reported, and left out of the interval, never entered as 0. Known-vs-unfamiliar AUROC stays descriptive, without an interval.
  - No p-values: no hypothesis test has been agreed, and the bootstrap tail count is not one.
  - Results are never called "significant", "not significant" or "equivalent". When an interval contains 0, the report says "the interval includes 0".
  - Everything else is descriptive.
- **Prevalence curve:** the unfamiliar acceptance rate is computed from counts, so it stays defined when one unfamiliar group is empty. With no unfamiliar photos the curve is given at π = 0 only. Bands are labelled "pointwise, approximate".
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

## Usage

```
python src/evaluation/run_evaluation.py --reliability-run <rel_run_id>
python validators/validate_c4.py "$VG_DATA_ROOT/outputs/evaluation/<eval_run_id>/run_manifest.json"
```

- `--config` and `--config-root` select another config; `--data-root` overrides `VG_DATA_ROOT`.
- `--no-figures` writes the tables only, for synthetic or debugging runs. Such a run prints `RESULT: INCOMPLETE`, exits 3, and `evaluation_summary.json` records `results_package_complete: false` with the missing figure files, so it is never a complete results package. The two figures need matplotlib (pinned in `requirements.txt`); without it, a run that asks for figures is refused before anything is written.
- Exit code: 0 means a complete results package was written and passed the checks below (`RESULT: OK`); 3 means the run was written and checked but is not a complete results package (`RESULT: INCOMPLETE`, for example a `--no-figures` run); 1 means it was refused or failed.
- Before any evaluation run is used as final results (the report, a readiness check), check it with `python src/evaluation/completeness.py <run folder>`: exit 0 and `RESULT: COMPLETE` only when the manifest status is `ok`, the summary records `results_package_complete: true`, and every R1-R8 file exists and is recorded in the manifest; exit 3 and each problem otherwise. It does not replace the contract-4 check or the `git_dirty` rule.
- A refused run writes nothing and creates no run folder. It is refused when the config has a null or invalid value (or a second unfamiliar map), the collection config's unfamiliar code lists are inconsistent, either input run fails its contract check or is marked `failed`, a primary-comparison configuration is missing, there are no known development or known final photos, or a final photo does not fall in exactly one group (an unfamiliar code missing from the mapping, or an unfamiliar photo without an `UNF:<code>` label).
- After writing, the run checks its own folder: every results file exists and no table uses the forbidden wording (a failure keeps the folder, with its manifest marked `failed`), and the manifest passes the contract-4 check.

### Config: `configs/evaluation/evaluation-v1.json`

| Key | Meaning |
|---|---|
| `seeds.bootstrap` | Seed of the paired item bootstrap for the three primary comparisons (10,000 resamples, 95%, fixed in code) |
| `seeds.prevalence_bands` | Seed of the stratified item bootstrap for the prevalence-curve bands |
| `prevalence_bands.n_resamples`, `prevalence_bands.level` | Number of resamples and the band level (between 0 and 1) |

### Run folder

Each run folder `VG_DATA_ROOT/outputs/evaluation/<eval_run_id>/` holds the results package above, plus:

| File | Contents |
|---|---|
| `threshold_records.csv` | Each configuration's τ, N, A, E and branch, written before any final photo is used |
| `evaluation_summary.json` | Photo counts per split and group, the actual unfamiliar share π̂ and grocery share q̂, the bootstrap and band settings with their seeds, any input warnings, and `results_package_complete` with `missing_result_files` |
| `run_manifest.json` | Contract 4, with `upstream_run_ids` (the reliability run, then its scored inference run) |

Every CSV row starts with `eval_run_id` and `upstream_run_ids`; each figure carries both in its caption and in its PNG metadata.

## Tests

`tests/test_evaluation.py` uses hand-computed toy examples and synthetic runs from `tests/synthetic_runs.py`. It covers:

- **Metrics:** a 10-photo toy with tie groups against hand-computed AURC and AUROC; risk undefined (never 0) with no acceptances; AUROC ties counted as ½; AURC unchanged when scores are replaced by their ranks.
- **The threshold rule:** its four worked examples (main branch, fallback 1, accept none, a tie group kept whole) and the integer tests at their boundaries.
- **No peeking:** thresholds are chosen with the final photos replaced by an object that fails on any use, and scrambling the final scores leaves every threshold unchanged.
- **The bootstrap:** items resampled with all their photos, one resample shared by every configuration, a fixed seed reproducing the intervals, and resamples with no errors kept and counted.
- **R3 AUROC interval:** weighted AUROC against hand-computed resamples (1, 1/2, 7/8, undefined) and against explicit repetition, the same resamples as the AURC comparisons, and undefined resamples counted, never entered as 0.
- **Independent values:** the handoff's 10-photo toy (AURC 263/1050, AUROC 37/48, mid-ranks, fallback 1), the 4-photo AUROC 5/8, two matched-coverage cases and the prevalence identity (A_U = 7/40).
- **The prevalence curve:** equal to the pooled values at the actual composition (exactly with fractions), and defined when an unfamiliar group is empty.
- **Inputs:** the join by `image_id`, diagnostic rows dropped, each final photo in exactly one group, label-kind changes listed, and failed or invalid runs refused.
- **Complete runs:** every results file with its run IDs, a manifest that passes the contract-4 check, groups reported separately with counts, the wording rules, a rerun giving identical results, the command line, and a reliability run from the reliability stage evaluated end to end.
