# Figure and table requests

What the report needs from the evaluation runs. Each item is written by the evaluation code as one file in `VG_DATA_ROOT/outputs/evaluation/<eval_run_id>/`, named exactly as in the **File** column, and used in the report unchanged (numbers are never retyped by hand). Each file records the `eval` run ID and the run IDs it came from.

Methodology source: the team's approved decisions A-19 to A-24 (approved 2026-12-01), with the A-21 restriction below. If anything here seems to differ, ask the project lead; do not choose.

**Data used:** contract 1 `predictions.csv` (fields: `split`, `physical_item_id`, `true_label`, `label_kind`, `label_kind_at_collection`, `pred_label`, `top1_prob`, `condition`) joined on (`inference_run_id`, `image_id`) to contract 2 `reliability_scores.csv` (fields: `method`, `method_config_id`, `reliability_train_source`, `score`). A prediction is **correct** when `pred_label == true_label`; it is never correct for an `unfamiliar` row.

## Definitions

**Methods (four configurations; suggested `method_config_id`s):**

| Configuration | Suggested ID | Role |
|---|---|---|
| Baseline: top softmax probability | `baseline-top1-v1` | Reference |
| Logistic Regression, scores + features | `lr-scores-features-v1` | Primary |
| Small MLP, scores + features | `mlp-scores-features-v1` | Primary |
| Logistic Regression, scores only | `lr-scores-only-v1` | Planned ablation (the course-required design variation) |

**Strata (reported separately everywhere, with their own denominators):**
- **known:** `label_kind = known`.
- **grocery-unfamiliar:** `true_label` = `UNF:<code>` where the code is in `unfamiliar_codes_grocery` (`configs/collection/allowed_values.json`).
- **out-of-domain:** `true_label` = `UNF:<code>` where the code is in `unfamiliar_codes_out_of_domain`.
- **all photos (actual composition):** every final photo together.

Contract 3 does not change: map a label to its stratum with `src/collection/strata.py` (`unfamiliar_strata`, `stratum_of`). Real codes are added only after the type list is approved.

**Counts at a threshold τ** (a photo is accepted when its score ≥ τ; tied scores are accepted together):
- **N** = number of photos in the group being measured.
- **A** = number of **accepted** photos.
- **E** = number of accepted photos whose prediction is **incorrect**.
- Coverage = A / N. Selective risk = E / A. Selective accuracy = 1 − E / A.
- If A = 0: coverage = 0 and selective risk is **undefined (NaN), never 0**.

**Threshold rule (one τ per `method_config_id`, chosen on `team_dev` known photos only, N = the dev photo count):**
1. Candidates: every distinct development score, plus "accept none" (τ = +∞). Read scores at full precision from the CSV text; never round.
2. Integer tests (no floating-point percentages):
   - coverage ≥ 80% ⇔ `5*A >= 4*N`;
   - risk ≤ 5% ⇔ `20*E <= A` **and** `A > 0`.
3. **Main branch:** choose the **highest** τ that passes both tests.
4. **Fallback 1:** if no τ passes both, choose the **lowest** τ that passes the risk test (`A > 0` and `20*E <= A`).
5. **Fallback 2:** if no τ passes the risk test, accept none (τ = +∞).
6. Apply each τ **once, unchanged** to `team_final`. `team_final` is never read while choosing τ.

## Rules for every item

- Final results use `split = team_final` only. `team_dev` (known items only) is used only to choose thresholds. GSD rows are never reported as final results.
- Every rate is shown with its count (for example "160/200"), so the denominator is always visible.
- **Required wording in the report:** 80% known-category coverage does not show that the 80%-of-all-images target was met. Known-only figures are never presented as meeting the all-images target.

## Required items

| ID | File | What it shows | Report section |
|---|---|---|---|
| R1 | `fig_risk_coverage_known.png` | Risk–coverage curves on **known** final photos, one line per `method_config_id` | 5 |
| R2 | `table_aurc.csv` | See **R2 details** below | 5 |
| R3 | `table_auroc.csv` | Error-detection AUROC (correct vs wrong, known final photos; ties count ½) per method, with a paired item-bootstrap interval labelled approximate. If there are no errors (or no correct predictions) the value is undefined: write `NaN` and say why. Report the fraction of bootstrap resamples where AUROC was undefined. Also, **descriptive only**: known-vs-unfamiliar AUROC per method (A-21) | 5 |
| R4 | `table_thresholds.csv` | Per `method_config_id`: τ, the branch used (`main`, `fallback_1`, `fallback_2`), and development N, A and E. Then on final photos, N, A, E, coverage and selective risk for each stratum: **known**, **grocery-unfamiliar**, **out-of-domain**, **all photos (actual composition)** | 5 |
| R5 | `table_literal_target.csv` | The literal target per method, on **all** final photos at the actual composition: coverage ≥ 80% **and** selective accuracy ≥ 95%, yes or no, with N, A and E | 2, 5 |
| R6 | `fig_prevalence_sensitivity.png` (+ `table_prevalence_sensitivity.csv`) | Prevalence sensitivity curve, see **R6 details** below. **Caption must say it is not an estimate of real-world prevalence** | 5 |
| R7 | `table_matched_coverage.csv` | Per method on known final photos: the highest τ whose final known coverage is ≥ 80% (same tie rule), with the achieved coverage, A, E and selective risk. Labelled **"secondary analytical comparison, not an independently selected deployment operating point"** (A-21 wording) | 5 |
| R8 | `table_label_kind_changes.csv` | Team photos whose `label_kind` differs from `label_kind_at_collection` because the category list changed (empty table if none) | 4, 5 |

### R2 details: AURC and the three comparisons

- **AURC** per method on known final photos. Sort the distinct scores from high to low into tie groups; AURC = Σ over groups of (photos in the group / N) × (cumulative E / cumulative A) at the end of that group. Lower is better. Hand check: scores [0.9, 0.9, 0.8, 0.7] with incorrect = [no, yes, no, yes] give AURC = 0.4583.
- **The three pre-declared comparisons**, each ΔAURC = AURC(first) − AURC(second):
  1. LR (scores + features) vs baseline.
  2. MLP (scores + features) vs baseline.
  3. LR (scores + features) vs LR (scores only).
- **Intervals:** a paired physical-item bootstrap with B = 10,000 and a recorded seed.
  - Resample `physical_item_id`s with replacement, taking both photos of each item together.
  - Use the **same** resampled items for every method.
  - Recompute AURC in full for each resample.
  - Report the 95% percentile interval, labelled **approximate**.
- **Keep** resamples that contain no errors (every AURC is then 0). Do not drop them.
- **Also report** in the same table:
  - the number of known final errors;
  - the number of physical items with at least one error;
  - the fraction of resamples with zero errors.
- **Caption / text must say:** the intervals are approximate; percentile intervals can be unstable (and too narrow) when only a few items have errors; and they are conditional on the trained models and on the items and categories that were sampled.
- **No p-values and no significance claims.** The test procedure in A-21 is awaiting the project lead's decision.
  - Do not add permutation p-values, Holm-adjusted p-values or the words "significant" / "not significant" until the project lead approves a test and this list is updated.
  - Never describe an interval that includes 0 as showing the methods are "equivalent". Say "the interval includes 0".

### R6 details: prevalence sensitivity curve

At each method's R4 threshold, from final photos:
- C_K = known coverage, and a_K = known accepted-and-correct photos / known photos;
- A_G = grocery-unfamiliar coverage, and A_O = out-of-domain coverage.

Calculation:
- q = grocery-unfamiliar photos / (grocery-unfamiliar + out-of-domain photos) **in the actual final export**. q is fixed from counts, never tuned.
- A_U = q·A_G + (1 − q)·A_O. **Compute it from counts:** A_U = (accepted grocery-unfamiliar + accepted out-of-domain) / (grocery-unfamiliar + out-of-domain photos). This is the same number when both strata have photos, and it stays defined when one stratum is empty (that stratum contributes no photos; never compute 0 × 0/0). Use `unfamiliar_acceptance()` in `src/collection/strata.py`.
- If there are **no unfamiliar photos at all**, A_U is undefined: do not draw R6 beyond π = 0, and say so in the caption.
- Coverage(π) = (1 − π)·C_K + π·A_U.
- SelectiveAccuracy(π) = (1 − π)·a_K / Coverage(π), undefined when Coverage(π) = 0.

Plotting:
- Plot π from 0 to 0.5 and mark the actual π (unfamiliar photos / all final photos).
- Bands: a stratified item bootstrap that resamples each stratum separately at its own item count, both photos together. Label the bands "pointwise, approximate".
- Unit check: at the actual π and q, the curve must equal the R4/R5 all-photo values exactly.

## Additional items (if time allows)

| ID | File | What it shows | Report section |
|---|---|---|---|
| X1 | `table_dataset_counts.csv` | Photo and item counts by split, stratum and condition, from `team_images.csv` (the collection export can produce this) | 4 |
| X2 | `table_design_variations.csv` | One row per configuration actually run (including any optional arm): AUROC and AURC, descriptive only | 3, 5 |
| X3 | `table_by_condition.csv` | Per method and condition (`PLN`, `CLT`, `HND`, `BAG`): N, A, E, coverage, selective accuracy | 5 |
| X4 | `fig_risk_coverage_all.png` | Risk–coverage curves on all final photos at the actual composition, labelled with the composition | 5 |
| X5 | `fig_examples.png` | A few final photos: accepted correct, accepted wrong, sent to review. Only photos with no faces, screens, addresses or receipts | 5, video |
| X6 | `table_classifier_accuracy.csv` | Classifier top-1 accuracy on known team photos; GSD validation/test as a diagnostic only, clearly labelled | 3 |
| X7 | `fig_system_diagram.png` | Pipeline diagram, drawn by the team (not an evaluation output) | 3, video |

## Open questions (for the project lead, not the evaluation owner)
1. A-21: which inferential test, if any, is approved for the three comparisons (R2 has no p-values until then).
2. Figure format (PNG size) for the report and the video.
