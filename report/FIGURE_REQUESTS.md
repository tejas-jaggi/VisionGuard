# Figure and table requests

What the report needs from the evaluation runs. Each item is written by the evaluation code as one file in `VG_DATA_ROOT/outputs/evaluation/<eval_run_id>/`, named exactly as in the **File** column, and used in the report unchanged (numbers are never retyped by hand). Each file records the run IDs it came from.

**Data used:** contract 1 `predictions.csv` (fields: `split`, `physical_item_id`, `true_label`, `label_kind`, `label_kind_at_collection`, `pred_label`, `top1_prob`, `condition`) joined on (`inference_run_id`, `image_id`) to contract 2 `reliability_scores.csv` (fields: `method`, `method_config_id`, `reliability_train_source`, `score`). A prediction is correct when `pred_label == true_label`; it is never correct for an `unfamiliar` row.

**Strata (reported separately everywhere):**
- **known:** `label_kind = known`.
- **grocery-unfamiliar:** unfamiliar grocery items (`true_label` = `UNF:<code>` with a grocery code).
- **out-of-domain:** unfamiliar non-grocery items (`UNF:<code>` with an out-of-domain code).
- **all photos (actual composition):** every final photo together.

Which `UNF:` codes belong to which stratum comes from the collection config once the unfamiliar types are approved (how the stratum is recorded is still to be agreed; contract 3 does not change).

**Rules for every item:**
- Final results use `split = team_final` only. `team_dev` (known items only) is used only to choose thresholds. GSD rows are never reported as final results.
- Methods: `baseline`, `lr`, `mlp` (one row or curve per `method_config_id`).
- **Required wording in the report:** 80% known-category coverage does not show that the 80%-of-all-images target was met.

## Required items

| ID | File | What it shows | Report section |
|---|---|---|---|
| R1 | `fig_risk_coverage_known.png` | Risk–coverage curves on **known** final photos, one line per method | 5 |
| R2 | `table_aurc.csv` | AURC per method, and the three ΔAURC comparisons (LR vs baseline, MLP vs baseline, MLP vs LR) with 95% confidence intervals and Holm-adjusted p-values (paired item-level bootstrap: both photos of an item resampled together; record resamples and seed) | 5 |
| R3 | `table_auroc.csv` | Error-detection AUROC (correct vs wrong) per method | 5 |
| R4 | `table_thresholds.csv` | Per method: threshold τ, which branch of the threshold rule was used, development A and E; then on final photos, coverage, selective risk, A and E for each stratum: **known**, **grocery-unfamiliar**, **out-of-domain**, **all photos (actual composition)** | 5 |
| R5 | `table_literal_target.csv` | The literal target per method: all-photo coverage ≥ 80% **and** accuracy on accepted photos ≥ 95%: yes or no | 2, 5 |
| R6 | `fig_prevalence_sensitivity.png` (+ `table_prevalence_sensitivity.csv`) | Prevalence sensitivity curve: results as the share of unfamiliar photos π varies over [0, 0.5], with the actual composition marked and pointwise bands. **Caption must say it is not an estimate of real-world prevalence** | 5 |
| R7 | `table_matched_coverage.csv` | Per method at a cut-off set for 80% coverage on the final set: selective accuracy and risk. Labelled **"secondary, not an independently selected operating point"** | 5 |
| R8 | `table_label_kind_changes.csv` | Team photos whose `label_kind` differs from `label_kind_at_collection` because the category list changed (empty table if none) | 4, 5 |

## Additional items (if time allows)

| ID | File | What it shows | Report section |
|---|---|---|---|
| X1 | `table_dataset_counts.csv` | Photo and item counts by split, stratum and condition, from `team_images.csv` (the collection export can produce this) | 4 |
| X2 | `table_design_variations.csv` | One row per design variation actually run: AUROC and AURC (the course requires varying key design decisions, so this one is needed in some form) | 3, 5 |
| X3 | `table_by_condition.csv` | Per method and condition (`PLN`, `CLT`, `HND`, `BAG`): coverage, selective accuracy, photo count | 5 |
| X4 | `fig_risk_coverage_all.png` | Risk–coverage curves on all final photos | 5 |
| X5 | `fig_examples.png` | A few final photos: accepted correct, accepted wrong, sent to review. Only photos with no faces, screens, addresses or receipts | 5, video |
| X6 | `table_classifier_accuracy.csv` | Classifier top-1 accuracy on known team photos; GSD validation/test as a diagnostic only, clearly labelled | 3 |
| X7 | `fig_system_diagram.png` | Pipeline diagram, drawn by the team (not an evaluation output) | 3, video |

## Questions for the evaluation owner
1. Confirm the definitions of A and E in R4, and the names of the threshold-rule branches.
2. Number of bootstrap resamples and seed.
3. Figure format (PNG size) for the report and the video.
