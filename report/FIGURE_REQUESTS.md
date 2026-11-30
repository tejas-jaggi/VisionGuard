# Figure and table requests

What the report needs from the evaluation runs. Each item is written by the evaluation code as one file in `VG_DATA_ROOT/outputs/evaluation/<eval_run_id>/`, named exactly as in the **File** column, and used in the report unchanged (numbers are never retyped by hand). Each file records the run IDs it came from.

**Data used:** contract 1 `predictions.csv` (fields: `split`, `physical_item_id`, `true_label`, `label_kind`, `label_kind_at_collection`, `pred_label`, `top1_prob`, `condition`) joined on (`inference_run_id`, `image_id`) to contract 2 `reliability_scores.csv` (fields: `method`, `method_config_id`, `reliability_train_source`, `score`). A prediction is correct when `pred_label == true_label`; it can never be correct for an `unfamiliar` row.

**Rules for every item:**
- Final results use `split = team_final` only. `team_dev` is used only to choose thresholds. GSD rows are never reported as final results.
- Known and unfamiliar photos are always reported separately (`label_kind`).
- Coverage is reported on two denominators until the team decides: all final photos, and known-category photos only.
- Methods: `baseline`, `lr`, `mlp` (one row or curve per `method_config_id`).

## Tables

| ID | File | What it shows | Report section | Priority |
|---|---|---|---|---|
| T1 | `table_main_results.csv` | Per method at the threshold chosen on development photos: threshold, coverage (both denominators), selective accuracy and risk on known photos, error-detection AUROC (correct vs wrong, known photos), number accepted, number of errors accepted. Plus whether the threshold met the target on development | 5 | Must |
| T2 | `table_matched_coverage.csv` | Per method at a cut-off set for 80% coverage on the final set itself: selective accuracy and risk. Labelled "comparison only, not a deployable threshold" | 5 | Must |
| T3 | `table_significance.csv` | Paired item-level bootstrap (both photos of an item resampled together): LR vs baseline and MLP vs baseline; difference in selective accuracy (and AUROC), 95% interval, raw p-value, Holm-adjusted p-value, number of resamples, seed | 5 | Must |
| T4 | `table_unfamiliar.csv` | Per method, on unfamiliar photos: rejection rate at the development threshold; AUROC separating known from unfamiliar photos; count of unfamiliar photos | 5 | Must |
| T5 | `table_by_condition.csv` | Per method and condition (`PLN`, `CLT`, `HND`, `BAG`): coverage, selective accuracy, photo count | 5 | Should |
| T6 | `table_design_variations.csv` | One row per design variation actually run (`method_config_id`, classifier run): AUROC, selective accuracy at matched coverage | 3, 5 | Must (course requires varying design decisions) |
| T7 | `table_classifier_accuracy.csv` | Classifier top-1 accuracy on known team photos (dev and final), and on GSD validation/test as a diagnostic only, clearly labelled | 3, 5 | Should |
| T8 | `table_dataset_counts.csv` | Photo and item counts by split, `label_kind` and condition, from `team_images.csv` (the collection export can produce this) | 4 | Must |
| T9 | `table_label_kind_changes.csv` | Any team photo whose `label_kind` differs from `label_kind_at_collection` because the category list changed (empty table if none) | 4, 5 | Must if any |

## Figures

| ID | File | What it shows | Report section | Priority |
|---|---|---|---|---|
| F1 | `fig_risk_coverage_known.png` | Risk–coverage curves on known final photos, one line per method; development threshold marked on each line; 80% coverage and 5% risk guide lines | 5 | Must |
| F2 | `fig_risk_coverage_all.png` | Same as F1 on all final photos (known and unfamiliar) | 5 | Must |
| F3 | `fig_roc_error_detection.png` | ROC curves for correct vs wrong predictions on known final photos, AUROC in the legend | 5 | Should |
| F4 | `fig_examples.png` | A small grid of final photos: accepted correct, accepted wrong, sent to review; caption with predicted label and score. Only photos with no faces, screens, addresses or receipts | 5, video | Should |
| F5 | `fig_score_histograms.png` | Reliability score distributions for correct, wrong and unfamiliar photos, per method | 5 | Nice |
| F6 | `fig_system_diagram.png` | Pipeline diagram (drawn by hand by the team; not an evaluation output) | 3, video | Must |

## Questions for the evaluation owner
1. Number of bootstrap resamples and seed.
2. Whether AUROC differences are also tested, or only selective accuracy.
3. File format of figures (PNG at what size) for the report and video.
