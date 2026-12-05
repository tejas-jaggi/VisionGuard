# Report outline

Draft structure of the final report, mapped line by line to the course grading items. Every number in the final report comes from the evaluation outputs (see `FIGURE_REQUESTS.md`); nothing is typed in before it exists.

**Status key:** `todo` = not started · `draft` = being written · `waiting` = needs results or a team decision · `done`

**Owner key:** each person writes the sections for their own part. `Lead` = report lead (assembly, consistency). Names are filled in by the team; never write netIDs or emails here.

## Submission checklist (deductions)

| Item | Penalty if missing | Where it goes | Status |
|---|---|---|---|
| Valid link to the code repository | Report not graded; −30 | Front matter and section 8 | todo |
| Link to the data, or a description of the data if it is confidential | −30 | Section 4.5 and section 8 | waiting (how the data link is provided is not decided) |
| Group contributions listed | −10 | Section 9 | todo |
| Acknowledgements | required | Section 10 | todo |
| Test data is not from an ML source (no dataset made for ML in the final evaluation) | −20 | Section 4 states it explicitly | todo |
| One submission per group on Gradescope, all members added | required | — | todo |

## 1. Front matter
- Title, group members, course, date.
- Links: code repository; data (or data description).

## 2. Problem description (15 points)

| Rubric item | What to write | Owner | Status |
|---|---|---|---|
| Goal and motivation | Photos of grocery items are checked during returns or inventory. Checking every photo by hand is slow; accepting every prediction lets errors through. Goal: accept as many photos as possible while keeping accepted predictions highly accurate | Lead | todo |
| Use case | A worker photographs an item; the system predicts the category, scores how reliable that prediction is, and accepts it or sends it to a person. Worked example: a clear banana photo scored 0.97 is accepted; a blurry photo scored 0.41 goes to review (illustrative, not results) | Lead | todo |
| Formulation as an ML problem | Input: an RGB photo. Output: a category ID, a reliability score in [0, 1] and an accept/review decision. Two learning problems: (a) image classification; (b) predicting whether (a)'s prediction is correct. Target from the proposal: at least 95% accuracy on accepted predictions while handling 80% of photos automatically, stated as a target, not a guaranteed result. Report the literal target on all photos (R5). Required wording: 80% known-category coverage does not show that the 80%-of-all-images target was met | Lead | todo |

## 3. ML approach (40 points)

| Rubric item | Points | What to write | Owner | Status |
|---|---|---|---|---|
| Design of a baseline and at least one approach, well explained and justified | 5 | Shared classifier: ImageNet-pretrained ResNet-18 fine-tuned on the known categories; why one shared classifier (all methods judge the same predictions). Baseline: accept when the top softmax probability exceeds a threshold. Approach 1: logistic regression predicting "prediction is correct". Approach 2: small MLP predicting the same. Inputs to the reliability models (scores, and possibly image features). A system diagram | Classifier owner; reliability owner | todo |
| Training approach and hyperparameters | 5 | Classifier: data used, preprocessing, fine-tuning depth, optimiser, epochs, learning rate, how the checkpoint was chosen. Reliability models: training rows come only from images the classifier did not train on (why: otherwise they see almost no errors); the training source used (GSD test split or cross-fitting); target = 1 if the prediction is correct, else 0; features; LR regularisation; MLP size; how hyperparameters were chosen without touching team photos | Classifier owner; reliability owner | waiting |
| Quality and innovation | 15–30 | Reliability as a learned second model rather than a fixed confidence cut-off; the known vs unfamiliar split; leakage controls (classifier and reliability training kept apart; team dev and final items kept apart) | All | todo |
| Design variations | (supports the above and section 5) | The course requires varying key design decisions. List the variations actually run, e.g. scores only vs scores plus features, MLP size, fine-tuning depth | Reliability owner; classifier owner | waiting (variations not chosen) |

## 4. Data (40 points)

| Rubric item | Points | What to write | Owner | Status |
|---|---|---|---|---|
| Sources and collection process | 5 | **4.1 Training data:** GroceryStoreDataset (cite it; MIT licence; images not redistributed); which splits train what. **4.2 Team photos:** collected by the group, never from an ML dataset; categories (known list, unfamiliar item types); photo conditions (plain background, cluttered background, held in hand, in a clear bag); two conditions per item; ID-card photo per item; phones and settings; GPS removed | Collection lead; classifier owner (4.1) | todo |
| Curation and organisation | 5 | **4.3 Annotation pipeline:** label source (PLU sticker, shelf tag, receipt); every usable photo label-checked by someone other than its collector; manifest columns; automated validation (JPEG integrity, no GPS, file fingerprints, no item in both splits); export to `team_images.csv`. **4.4 Splits:** development photos (25 known items × 2 photos, known items only; used only to choose thresholds) and final evaluation photos (reported once): known items, plus unfamiliar items in two separate strata (target: 20 grocery-unfamiliar types and 4 out-of-domain types, 1 item × 2 photos each; record the actual structure if a fallback is used). No physical item in both splits; pilot photos excluded from everything. Table of counts per split, stratum and condition (X1) | Collection lead | waiting (counts) |
| Quality, effort and innovation | 15–30 | Effort (photos, items, stores, hours), the controlled conditions, unfamiliar items, automated checks. **4.5 Data availability:** link or description | Collection lead | waiting |

## 5. Experiments and analysis (40 points)

| Rubric item | Points | What to write | Owner | Status |
|---|---|---|---|---|
| Results clearly presented | 10 | Metric definitions: coverage, selective risk/accuracy, risk–coverage curve, AURC, error-detection AUROC. Risk–coverage curves on known photos (R1), AURC and AUROC tables (R2, R3), threshold table for each stratum: known, grocery-unfamiliar, out-of-domain, all photos (R4) | Evaluation owner | waiting |
| Conclusions well justified and sound | 10 | The three pre-declared ΔAURC comparisons (LR scores+features vs baseline, MLP scores+features vs baseline, LR scores+features vs LR scores-only) with approximate 95% paired item-bootstrap intervals (R2). Significance testing is pending the project lead's decision on A-21: no p-values or "significant" wording until it is approved; never claim equivalence. Whether the literal target was met (R5). Prevalence sensitivity curve (R6), with the caption saying it is not an estimate of real-world prevalence. Matched-80% coverage table (R7) labelled "secondary analytical comparison, not an independently selected deployment operating point". Label-kind changes (R8) | Evaluation owner; all | waiting |
| Quality, thoroughness and innovation | 10–20 | Per-condition breakdown (X3), design variations (X2), failure examples (X5), limitations: few errors in a small development set, unfamiliar items that resemble known ones, GSD validation split missing some categories | All | waiting |

## 6. Application / demo (optional)
- How a worker would use it; screenshot or notebook walk-through of accept vs review.

## 7. Limitations and future work
- Small team-collected test set; single store region; threshold chosen on few development errors; possible look-alike unfamiliar items.

## 8. Code and data links
- Repository link and the commit used for final results (final results only come from runs with no uncommitted code).
- Data link or data description.

## 9. Group contributions
- Filled from `CONTRIBUTIONS.md` at the end. One short paragraph per person.

## 10. Acknowledgements
- GroceryStoreDataset authors (with citation); course staff; any tools or AI assistance used, as the course rules require. Slides and video are made without AI.

## Open items for the team
1. How the data link is provided (dataset images are not redistributed; team photos may be private).
2. Which design variations are run.
3. How the Data section is split between the collection lead and the classifier owner.
4. Report template and submission format (check the course site).
