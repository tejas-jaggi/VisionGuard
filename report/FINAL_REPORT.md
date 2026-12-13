# VisionGuard: Knowing When a Grocery Classifier Should Ask for Help

**CS 441 Final Project, Fall 2026**

| Group Member Names | NetIDs |
|---|---|
| Tejas Jaggi | tejasj2 |
| Hriday Agarwal | hda3 |
| Aditya Dilip | adityad6 |

**Code:** <https://github.com/tejas-jaggi/VisionGuard>. The final reliability and evaluation results were produced at commit
[`9ad380b`](https://github.com/tejas-jaggi/VisionGuard/commit/9ad380bad8c3b2b1a7af4821d89ea211771d583d); the classifier
was trained and the photo list exported at the earlier commit `caf2716` (details in Section 6.1).
**Data:** training data is the public GroceryStoreDataset [1]. Our own photos are **restricted**; see the data card,
<https://github.com/tejas-jaggi/VisionGuard/blob/main/DATA_CARD.md>, and Section 3.1.5.
**Video:** [VIDEO URL — to be inserted]

---

## Summary

VisionGuard classifies a photo of a grocery item, gives the prediction a reliability score, and either accepts it or
sends it to a person. We asked: **do learned reliability models (logistic regression and a small neural network)
pick out wrong predictions better than the classifier's own confidence?**

We fine-tuned a ResNet-18 [2] on the public GroceryStoreDataset (GSD) and trained three learned reliability models. We
then collected 90 photos of 45 real items ourselves: 10 photos (5 items) were used only to choose thresholds, and 80
photos (40 items) formed the final test.

- **The learned models did not beat plain confidence.** On the 36 final photos of known items, confidence had the best
  AURC (0.557, lower is better) and the best error-detection AUROC (0.722); the learned models had AURC 0.599–0.732 and
  AUROC 0.351–0.503. All three planned comparison intervals include zero, so the data cannot rank the methods.
- **The classifier did not transfer to our photos.** It was right on 86% of GSD test photos but on only 33% (12/36) of
  our final known-item photos, and GSD accuracy is still 86% on the same 15 categories. No method met the proposal's
  target (95% accuracy while handling 80% of photos).
- **What might explain it (post-hoc and descriptive, not proven causes).** Our photos lie far from the GSD photos in
  the classifier's feature space; bag photos were correct less often than hand photos of the same items; and even on
  GSD, the learned models did not score above confidence. These patterns are consistent with a shift between the public
  benchmark photos and our photos, but our small sample cannot show why the gap occurred.

---

## 1. Problem Description

### 1.1 Motivation

Image classifiers can be very accurate on benchmark photos, yet still be wrong with high confidence and unable to tell
when a photo is unlike their training data. VisionGuard asks whether a second, learned model can decide which of a
grocery classifier's predictions to trust better than the classifier's own confidence. We wanted to learn computer
vision and, above all, to understand why models give confident wrong answers and whether those answers can be caught.

### 1.2 Use case

The user is a store or warehouse worker who checks product photos during returns or inventory counts. The worker takes
a photo; VisionGuard predicts the category (for example "Lemon") and a reliability score between 0 and 1. If the score
is at or above a threshold the prediction is **accepted** automatically; otherwise the photo goes to a person for
**review**. The benefit is that staff check only the uncertain photos instead of all of them, while fewer wrong labels
pass unchecked.

### 1.3 Formalize the machine learning problem

| | |
|---|---|
| **Input** | One RGB photo of a grocery item |
| **Output** | One of 22 known categories, a reliability score in [0, 1], and a decision: accept or review |
| **Learning problem 1** | Image classification with 22 classes |
| **Learning problem 2** | Binary prediction of whether the classifier's prediction on this photo is correct (the reliability model) |
| **Main metric** | Selective risk vs coverage [3]: if we accept a share of photos (coverage), what share of the accepted ones is wrong (selective risk)? Summarised as the area under the risk–coverage curve (AURC) |
| **Supporting metric** | Error-detection AUROC: how well the score ranks correct predictions above wrong ones |
| **Target (from our proposal)** | At least 95% accuracy on accepted predictions while automatically handling 80% of photos. This was a target to test, not a promise |

The system must also cope with items that are **not** in its category list, which we call *unfamiliar* items. The
classifier always outputs one of its 22 categories, so any prediction on an unfamiliar item is wrong by definition and
the safe behaviour is to send it to review. Following the feedback on our proposal, we report known categories and
unfamiliar items **separately**.

---

## 2. ML Approach

### 2.1 Approach design

```
photo ──► ResNet-18 classifier ──► predicted category + 22 softmax scores + 512 image features
                                              │
                      reliability score (0–1, higher = more likely correct), from one of 4 methods:
                        1. Baseline: the classifier's top softmax probability (no training)
                        2. Logistic regression on scores + features
                        3. Small MLP on scores + features
                        4. Logistic regression on scores only (exploratory ablation)
                                              │
                            score ≥ threshold ──► accept      otherwise ──► human review
```

**One shared classifier.** All four reliability methods judge the **same** predictions, so any difference between them
comes only from the reliability score.

**The classifier.** ResNet-18 [2] pretrained on ImageNet, with every layer fine-tuned on our 22 categories. It is small
enough to train on a laptop CPU, and pretrained features work well with a few hundred training images.

| Setting | Value |
|---|---|
| Training images | GSD train split, 782 images in 22 categories |
| Preprocessing | Resize the shorter side to 256, centre-crop to 224, ImageNet normalisation, random horizontal flip during training |
| Optimizer | SGD, learning rate 0.001, momentum 0.9, weight decay 0.0001 |
| Epochs and batch size | 30 epochs, batch size 32 |
| Checkpoint choice | The epoch with the best accuracy on the GSD validation split (94 images): epoch 25 of 30, at 81/94 = 86.2%. This is a selection score, not a test result |
| Reproducibility | Seed 0, deterministic CPU run, recorded in a run manifest with the code version and file hashes |

GSD test images were never used to train the classifier or to choose its checkpoint. *Limitation:* the GSD validation
split has no images for Garlic, Green Bell Pepper or Red Delicious, so checkpoint selection saw only 19 of the 22
categories.

**Baseline: confidence threshold.** The reliability score is the classifier's largest softmax probability. It is the
simplest and most common approach, so a learned method must beat it to be worth the extra complexity.

**Proposed approaches: learned reliability models.** Each predicts *"is the classifier's prediction on this photo
correct?"* (1 = correct, 0 = wrong). We used scikit-learn [4].

| Model | Inputs | Hyperparameter search | Selected (CV ROC-AUC) |
|---|---|---|---|
| Logistic regression (LR) | 22 softmax scores + 512 penultimate-layer features (534 numbers) | C ∈ {0.0001, …, 100} (7 values) | C = 0.01 (0.8224) |
| Small MLP | The same 534 numbers | One hidden layer of 32 or 128 units; alpha ∈ {0.0001, …, 1} (5 values); Adam, learning rate 0.001, early stopping | 32 units, alpha = 0.0001, stopped after 27 iterations (0.8349) |
| LR, scores only (exploratory ablation) | Only the 22 softmax scores | Same grid as LR | C = 0.001 (0.7991) |

Inputs are standardised inside each model pipeline. Hyperparameters were chosen by 5-fold cross-validation (seed 0)
stratified by correct/wrong, using ROC-AUC, and each model was then refit on all training rows. **The folds split
photos one by one (row-based); they are not grouped by physical object**, so photos of the same object can fall in
different folds (see Section 4.2.3).

Comparing LR with the MLP tests whether a non-linear model helps; comparing scores + features with scores only tests
whether the image features add information. This is how we varied key design decisions.

**Reliability training data.** The proposal feedback warned that a reliability model trained on images the classifier
has already seen "will see almost no errors". So we trained the reliability models on classifier predictions for the
**GSD test split**, which the classifier never trained on:

- GSD test has 2,485 photos. The 764 photos in our 22 categories have a correct/wrong answer and are the training rows;
  the classifier was right on 658 and wrong on 106.
- The other 1,721 photos belong to categories outside our list and were left out.
- None of our own photos were used to train anything.

**Choosing the accept threshold.** Each method needs one threshold τ (accept if score ≥ τ). The rule was fixed before
any final result was seen:

1. Use only the **development photos** (known items from our own collection, never used in the final test).
2. Choose the highest τ that gives at least 80% coverage **and** at most 5% errors among accepted photos, checked with
   exact integer tests: 5A ≥ 4N and 20E ≤ A, where N = photos, A = accepted, E = accepted errors.
3. If no τ meets both, use **fallback 1**: the lowest τ that meets the error limit.
4. If no τ meets even that, use **fallback 2**: accept nothing.
5. Photos with tied scores are accepted together. The chosen τ is then applied **once, unchanged**, to the final photos.

### 2.2 Approach innovation

- **An evaluation plan fixed in advance.** The thresholds rule, the metrics, the three planned comparisons and the
  bootstrap settings were fixed in the evaluation code and configuration before the final run, and the final evaluation
  was run exactly once.
- **Leakage control:** the classifier never saw GSD test or our photos; the reliability models never saw our photos;
  development and final items are different physical objects.
- **Known and unfamiliar results reported separately,** as our proposal reviewer asked.
- **A reproducible pipeline.** Every stage (training, inference, reliability, evaluation) writes a run manifest with
  the code commit, a flag for uncommitted changes, the configuration hash and the hash of every input and output. By
  team rule, runs made from uncommitted code were not used for final results; one early classifier run was discarded
  for this reason. Validators check the file formats passed between stages.

---

## 3. Data

### 3.1 Data design

#### 3.1.1 Training data: GroceryStoreDataset (GSD)

GSD [1] is a public dataset of grocery photos taken in stores with a phone camera. We picked 22 categories that are
easy to buy as single items in a US store:

> Golden Delicious, Granny Smith, Red Delicious, Avocado, Kiwi, Lemon, Lime, Mango, Orange, Pineapple, Pomegranate,
> Cantaloupe, Honeydew Melon, Cucumber, Garlic, Ginger, Yellow Onion, Green / Orange / Red / Yellow Bell Pepper, Zucchini.

| GSD split | Use | Photos |
|---|---|---|
| train | Classifier training | 782 |
| val | Classifier checkpoint choice | 94 (19 of 22 categories) |
| test | Training rows for the reliability models; also a reference for comparison | 764 in our categories (out of 2,485) |

**How GSD was used.** GSD was **not** the final evaluation data: every final result is measured on photos we collected
ourselves, as the course requires. GSD train and val were used for the classifier. Classifier predictions on GSD test
were used to train the reliability models, and GSD test also serves as a reference comparison with our photos
(Sections 4.1.1 and 4.1.6).

#### 3.1.2 Our own photos

We designed and collected our own test set. Each **physical item** is one distinct retail unit, such as one lemon; a
sealed pack (for example a box of strawberries) counts as one item. Each item has exactly two photos that go into the
model:

- **HND:** the item held in one hand.
- **BAG:** the same item inside a clear produce bag, at least half visible.

Most items also have one **ID photo**, usually of the shelf price tag, that records the evidence for its label. ID
photos are never shown to the model.

| Group | Role | Physical items | Model photos |
|---|---|---|---|
| Known, development | Threshold choice only | 5 | 10 |
| Known, final | Final test | 18 | 36 |
| Grocery-unfamiliar, final | Final test (produce not in our 22 categories, such as broccoli, strawberries and kale) | 19 | 38 |
| Out-of-domain, final | Final test (non-food objects: a shoe, a mug, a phone charger) | 3 | 6 |
| **Total** | | **45** | **90** |

The 23 known items cover 19 of the 22 categories. The 5 development items are one each of Granny Smith, Cantaloupe,
Honeydew Melon, Green Bell Pepper and Orange Bell Pepper. The 18 final items cover 15 categories: Avocado, Lemon and
Yellow Onion have two final items each, and the other 12 categories have one. Golden Delicious, Kiwi and Orange have
no item.

#### 3.1.3 Labels and curation

- **Every label has recorded evidence,** and its source is stored for each photo:
  - 40 of the 45 items: a shelf tag or a product sticker, photographed in the item's ID photo;
  - one Red Delicious apple: no ID photo; its price sticker is visible in its bag photo;
  - one chayote: no shelf tag or product label; a store employee identified it, and it has no ID photo;
  - the 3 out-of-domain objects: identified by the objects themselves (a shoe, a mug, a phone charger).
- **Two-person check.** Every model photo was label-checked by a team member other than the one who photographed it.
- **Automatic validation:** every model photo must be a JPEG that decodes fully, carries no GPS data and matches its
  recorded SHA-256 fingerprint; no physical item may appear in both the development and final sets.
- **Split fixed in advance.** Before collection, a seeded random draw assigned a development or final role to each
  planned item slot in every category. Each collected item took the role of its slot; no role was redrawn or moved
  after seeing photos or results.
- **One clean export.** The validated manifest is exported to a single photo list, the only input the models see.
- **Privacy.** The team confirmed that the 90 model photos show no faces or screens. We checked all 90 model files for
  EXIF GPS tags and XMP/IPTC location fields and found no location metadata. This check covers only the 90 model
  photos: some original camera files from the first session do contain GPS data, and the original, ID and rejected
  photos were not all audited, so none of them is shared. The model photos do show team members' hands.

#### 3.1.4 Collection deviations

- **Fewer known items than planned.** We planned 1 development and 3 final items for each of the 22 categories
  (88 items). On December 8 we collected one item in each of 20 categories (Kiwi was only sold in packs and Orange was
  not collected); one of these, labelled Golden Delicious, was later excluded because its sticker and shelf tag showed
  it was an Opal apple. On December 12, at the same store and under the same permission, we added a second item for
  Granny Smith, Lemon, Avocado and Yellow Onion; each took the final-split role already assigned to its slot (for
  Granny Smith, whose first item is in development, this is its only final item). The result is 23 known items:
  5 development and 18 final. This reduced sample was accepted after collection; it was not planned in advance.
- **Category gaps.** Golden Delicious, Kiwi and Orange have no item. Cantaloupe, Honeydew Melon, Green Bell Pepper and
  Orange Bell Pepper appear only in development. So the final known set covers **15 of the 22 categories**.
- **Unfamiliar items.** We planned 20 grocery-unfamiliar types plus 3 approved spare types. We collected 17 of the 20
  planned types; celery (only sold packaged), jicama (not stocked) and coconut (reason not recorded) were not
  collected. Two spares, blueberries and dragon fruit, were used, giving 19 items of 19 types instead of 20. Which spare
  stands in for which missing type was not recorded.
- **Retaken items.** Six unfamiliar items from the first session had a bag photo but no hand photo. New physical units
  of the same six types were photographed on December 12; the old records were kept and marked unusable.
- **ID photos.** The store ID photos show shelf tags or product stickers rather than the printed ID cards we first
  planned. The ID photos of the three out-of-domain objects show the ID card on a screen; ID photos are never model
  inputs. One turnip "hand" photo is a close-up of the held bag in which the hand is not visible; it was accepted as
  the hand photo with the project lead's approval.

#### 3.1.5 Data availability

GSD is public at <https://github.com/marcusklasson/GroceryStoreDataset>; our repository does not redistribute its
images. Our own photos and collection records are **restricted**: they are not in the public repository and are not
publicly downloadable, because they were taken inside a store and show team members' hands. The public code repository
contains the code, configurations, category lists, aggregate results and this report. The data card (`DATA_CARD.md`
in the repository) describes the photos: counts, conditions, labels, splits and limitations. There is no public
request process; access is limited to the team, and course staff who need to inspect the photos can contact the team
members listed above.

### 3.2 Data innovation/effort

- **Hand-collected, real-store test data.** 155 photo records (model and ID photos) were captured over two sessions,
  on December 8 and December 12. Grocery items were photographed in the same local supermarket in both sessions,
  with the store's permission; the three out-of-domain objects were photographed at home.
- **Careful curation.** 133 photos passed our checks: the 90 model photos and ID photos for 43 of the 45 items. The 22
  rejected photos are kept on record with a reason, for example the Opal apple above or a first attempt in which the
  item was barely inside the bag.
- **Label evidence and independent checks** for every item (Section 3.1.3), a pre-drawn development/final split, and a
  separate grocery-unfamiliar and out-of-domain population to test behaviour outside the category list.
- **Two controlled photo conditions** (hand and bag) for every item, which made the item-by-item comparison in
  Section 4.1.6 possible.

---

## 4. Experiments & Analysis

### 4.1 Experiments

#### 4.1.1 Classifier accuracy: GSD vs our photos

| Population | Role | Correct |
|---|---|---|
| GSD validation (19 categories) | Checkpoint choice | 81/94 (86%) |
| GSD test, our 22 categories | Reliability training rows | 658/764 (86%) |
| GSD test, the same 15 categories as our final set | Reference comparison | 422/492 (86%) |
| Our development photos | Threshold choice only | 2/10 (20%) |
| **Our final known photos** | **Final test** | **12/36 (33%)** |

The drop from 86% to 33% is the most important fact in this project, and everything below is affected by it. It is
**not** explained by the mix of categories: on the same 15 categories, GSD test accuracy is still 86%.

#### 4.1.2 Thresholds chosen on the development photos

With only 2 of 10 development photos classified correctly, no method could accept 80% of photos with at most 5%
errors. Every method fell back:

| Method | τ | Rule used | Development accepted / errors |
|---|---|---|---|
| Baseline (confidence) | 0.790 | Fallback 1 | 2/10 accepted, 0 errors |
| LR, scores + features | 0.966 | Fallback 1 | 1/10 accepted, 0 errors |
| MLP, scores + features | none (accept nothing) | Fallback 2 | 0/10 accepted |
| LR, scores only | 0.873 | Fallback 1 | 1/10 accepted, 0 errors |

*Limitation: with only 10 development photos (5 items) and 8 errors, these thresholds rest on 1–2 accepted photos each.*

#### 4.1.3 Main result: ranking quality on final known photos (18 items, 36 photos)

![Figure 1: risk–coverage curves](figures/fig_risk_coverage_known.png)

**Figure 1.** Risk–coverage curves [3] on the 36 final known photos. The x-axis is coverage (share of photos
accepted), the y-axis is selective risk (share of accepted photos that are wrong); lower is better. Legend:
`baseline-top1-v1` = confidence, `lr-scores-features-v1` = LR, `mlp-scores-features-v1` = MLP, `lr-scores-only-v1` =
scores-only LR. Evaluation run `eval-20261212-232654-12fd`.

| Method | AURC ↓ | Error-detection AUROC ↑ [approx. 95% interval] |
|---|---|---|
| **Baseline (confidence)** | **0.557** | **0.722** [0.57, 0.88] |
| MLP, scores + features | 0.599 | 0.503 [0.32, 0.71] |
| LR, scores + features | 0.640 | 0.455 [0.20, 0.74] |
| LR, scores only | 0.732 | 0.351 [0.10, 0.63] |

AUROC is computed from 12 correct and 24 wrong predictions; 0.5 means the score ranks correct and wrong predictions no
better than chance.

**The three planned comparisons.** These use an approximate paired bootstrap over physical items: 10,000 resamples,
seed 0, 95% percentile intervals, with both photos of an item always kept together. ΔAURC = first − second, so a
**negative** value favours the first method.

| Comparison | ΔAURC | Approx. 95% interval |
|---|---|---|
| LR (scores + features) vs baseline | +0.083 | [−0.054, 0.250]; includes 0 |
| MLP (scores + features) vs baseline | +0.042 | [−0.072, 0.213]; includes 0 |
| LR (scores + features) vs LR (scores only) | −0.093 | [−0.206, 0.049]; includes 0 |

- The point estimates favour the baseline over both learned models, and scores + features over scores only.
- All three intervals include zero, so we **cannot claim** that any method is better or worse than another.
- The intervals are approximate: they come from only 18 items, 15 of which have at least one error, and they are
  conditional on our trained models and on the items we happened to sample. We report intervals instead of p-values so
  that the uncertainty is visible; we did not run significance tests.

#### 4.1.4 At the chosen thresholds, by group (final photos)

| Method | Known: accepted, errors (of 36) | Grocery-unfamiliar: wrongly accepted (of 38) | Out-of-domain: wrongly accepted (of 6) | All 80 photos: accepted, correct among accepted |
|---|---|---|---|---|
| Baseline | 8 accepted, 4 errors | 6 | 0 | 14 (17.5%), 4/14 correct |
| LR, scores + features | 4 accepted, 2 errors | 8 | 1 | 13 (16.3%), 2/13 correct |
| MLP, scores + features | 0 | 0 | 0 | 0 (error rate undefined) |
| LR, scores only | 0 | 0 | 0 | 0 (error rate undefined) |

- **The original target was not met.** No method reached 80% coverage with 95% accuracy on all final photos.
- **Accept-none is safe but useless.** The MLP and scores-only LR accepted nothing, so they made no mistakes but did no
  useful work either.
- **Matched coverage (secondary).** As an extra comparison that is not a real operating point, we fixed coverage at
  80.6% (29 of 36 known photos) for every method. Accuracy among accepted photos was then 12/29 for the baseline, 10/29
  for the MLP, 8/29 for LR and 7/29 for scores-only LR. 80% coverage of known photos would not show that the
  80%-of-all-photos target was met.

#### 4.1.5 Unfamiliar items

The reliability scores separated known from unfamiliar photos only at about chance level (descriptive AUROC, positive
= known photo, 36 known vs 44 unfamiliar): baseline 0.52, MLP 0.47, LR 0.40, scores-only LR 0.57. At the chosen
thresholds, the baseline wrongly accepted 6 of 38 grocery-unfamiliar photos and LR accepted 8; the MLP and scores-only
LR accepted none. Only 3 out-of-domain objects (6 photos) were tested, which is too few for any strong conclusion. Our
evaluation also produced a sensitivity curve of all-photo coverage and accuracy as the unfamiliar share changes; we do
not show it, because its axis stops at 0.5 and so leaves out our actual share (0.55), and two of its four panels are
empty (those methods accepted nothing).

#### 4.1.6 Post-hoc analysis: GSD vs our photos

After the final run we did extra **post-hoc, descriptive** analysis of the existing outputs. No model was retrained, no
threshold was changed and the final evaluation was not re-run. These analyses were chosen after seeing the results;
they describe patterns and do not prove causes.

**Side by side.**

| Quantity | On GSD | On our photos |
|---|---|---|
| Classifier accuracy | 86% (658/764) | 33% (12/36 final known) |
| Median classifier confidence | 0.90 (492 photos, 15 shared categories) | 0.42 (36 final known photos) |
| Error-detection AUROC, **confidence** | 0.840 (mean of the same 5 CV folds) | 0.722 (final) |
| Error-detection AUROC, **MLP** | 0.835 (cross-validation) | 0.503 (final) |
| Error-detection AUROC, **LR** | 0.822 (cross-validation) | 0.455 (final) |
| Error-detection AUROC, **LR scores-only** | 0.799 (cross-validation) | 0.351 (final) |

**Even on GSD, no learned model scored above plain confidence.** Scored on the same 5 folds, confidence averaged
0.840 and the best learned model, the MLP, 0.835; the fold-to-fold spread is about 0.04–0.06, so this is an exploratory
comparison, not a test. It is also slightly in the learned models' favour, because their settings were *chosen* on
these same fold scores. So the learned models had no clear advantage to begin with, and they then dropped more than
confidence on our photos (MLP 0.835 → 0.503, confidence 0.840 → 0.722).

![Figure 2: classifier confidence, GSD vs our photos](figures/C_confidence_gsd_vs_team.png)

**Figure 2.** Histogram of the classifier's top-1 probability on GSD test photos of the 15 shared categories (left,
492 photos) and on our final known photos (right, 36 photos), stacked by correct and wrong predictions. The y-axes have
different scales.

![Figure 3: nearest-neighbour distance in feature space](figures/D_feature_nn_distance.png)

**Figure 3.** For each photo, the cosine distance to its nearest GSD photo in the classifier's 512-dimensional feature
space: GSD test photos to their nearest *other* GSD photo (blue, 492) and our final known photos to their nearest GSD
photo (orange, 36), 15 shared categories, shown as densities. This plot has no near-duplicate control.

- **Our photos are far from GSD.** The median distance from one of our photos to its nearest GSD photo is 0.254; a GSD
  photo's nearest *other* GSD photo is only 0.084 away.
- **Near-duplicate check.** GSD contains several shots of the same display, which makes GSD-to-GSD distances small. As
  a partial control, we ignored same-category GSD neighbours within ±10 file numbers. The GSD median then rises to
  0.108, but **23 of our 36 photos** are still farther away than 95% of GSD photos.
- **The nearest GSD photo usually has the wrong label.** It matches the true label for only 13 of our 36 photos,
  compared with 481 of 492 GSD photos.

These results show that our photos lie in a different region of the classifier's feature space. That is consistent
with a **domain shift** (different photo conditions between training and test), but this analysis cannot tell which
difference matters, if any: the bag, the hand, a single item vs a pile, the background, the lighting or the phone. A
2-D PCA view of the features explains only 24% of the variance and shows no clear separation, so we do not use it.

**Hand vs bag photos.** Each final known item has one hand photo and one bag photo:

| | Hand correct | Bag correct | Both correct | Only hand correct | Only bag correct | Neither |
|---|---|---|---|---|---|---|
| 18 final known items | **9/18** | **3/18** | 3 | **6** | **0** | 9 |

When the two photos of an item disagreed, the hand photo was the correct one in all 6 cases. This is an association in
a small sample, not evidence that the bag caused the errors: the two shots may also differ in other ways.

**The "Garlic" pattern.**

- Of our 90 photos, 31 were predicted to be "Garlic", but only 2 really are garlic. Garlic accounts for 12 of the 24
  wrong final known predictions and 16 of the 38 grocery-unfamiliar photos.
- It happens more often in bag photos: 22 of 45 bag photos vs 9 of 45 hand photos were called "Garlic".
- On GSD test, the model predicted Garlic 26 times for 25 real garlic photos, so it does not over-predict Garlic there.
- Garlic had only 25 training images, below the median of 33 per category, so this is not a training-imbalance effect.

| Example (final known photos) | Photo | Prediction (confidence) | Note |
|---|---|---|---|
| Ginger | Bag | Garlic (0.87) | The same item's hand photo is correct: Ginger (0.90) |
| Pomegranate | Bag | Garlic (0.91) | The most confident mistake among the 36 final known photos |
| Red Bell Pepper | Bag | Garlic (0.88) | Red Bell Pepper was 33/33 correct on GSD test |

*A possible explanation (a hypothesis we did not test):* GSD garlic photos show piles of white, papery bulbs, and our
bag photos show crumpled white plastic with bright highlights; the model may be matching that texture. Testing this
would need, for example, saliency maps or photos of the same items in different bags.

### 4.2 Conclusions

#### 4.2.1 Answer to the research question

**No: in our final test, learned reliability predictors did not improve on the simple confidence threshold.**
Confidence had the best AURC and AUROC on our final known photos (Section 4.1.3, Figure 1); the learned models were near
or below chance at ranking errors; all three planned comparison intervals include zero, so we cannot rank the methods;
and no method reached the proposal's target (Section 4.1.4).

#### 4.2.2 What we learned

1. **A classifier that looks strong on its own dataset can fail on new real-world photos.** 86% on GSD became 33% on
   our photos, even for the same categories (Section 4.1.1). Testing on data we collected ourselves exposed this.
2. **A learned "trust score" can be more fragile than the classifier's own confidence.** The learned models use the
   same image features, which differ between GSD and our photos (Figure 3). They looked fine in cross-validation on GSD
   but fell to about chance on our photos, while plain confidence kept some ranking ability (0.722).
3. **A simple baseline is hard to beat.** Even on GSD, the learned models did not score above confidence
   (Section 4.1.6). Measuring the baseline under the same conditions should come first.
4. **Small, honest test sets still teach something if the uncertainty is shown.** With 18 final known items the
   intervals are wide, and we report them instead of hiding them.

#### 4.2.3 Limitations

| Limitation | What it affects |
|---|---|
| 18 final known items (36 photos, 1–2 items per category); 5 development items; 3 out-of-domain objects | Wide intervals; per-category results are anecdotes |
| Only 10 development photos, with 8 errors | Every method fell back to a 1–2 photo threshold or accepted nothing |
| 15 of 22 categories in the final known set | Results do not cover Golden Delicious, Kiwi, Orange or the four development-only categories |
| Reliability CV folds split by photo (row-based), not by physical object; GSD has near-duplicates | GSD cross-validation scores and GSD-to-GSD distances may be optimistic for every method |
| Learned-model settings chosen on the same CV folds | Small selection optimism in their GSD scores |
| Three MLP settings scored the same best CV value to four decimals (0.8349) | The choice among them was effectively arbitrary |
| Hand vs bag is not a controlled experiment | The bag association is not proof of cause |
| Collection deviations (Section 3.1.4) | Fewer known items than planned; 19 instead of 20 unfamiliar types |
| Post-hoc analyses were chosen after seeing results | Descriptive only, not confirmatory |

#### 4.2.4 Future work

- **Close the gap at training time:** fine-tune with some photos taken like ours (hand-held, bagged, single item), or use
  stronger colour, crop and background augmentation, then test on a **new**, untouched test set.
- **Train reliability models on shifted data,** for example a held-out set of photos taken like ours.
- **Run controlled condition experiments:** photograph the same items with and without a bag and on different
  backgrounds, to test the bag hypothesis directly.
- **Collect more items,** with several per category, for tighter intervals and a larger development set.
- **Add an out-of-distribution detector,** such as feature-distance scores, since none of our scores separated
  unfamiliar items from known ones.

### 4.3 Experimental Thoroughness and Innovation

- Thresholds chosen on development photos only and applied once, unchanged, to the final photos (Section 2.1).
- Item-level paired bootstrap intervals for every planned comparison, instead of single numbers (Section 4.1.3).
- Known, grocery-unfamiliar and out-of-domain photos reported separately, with the literal target checked on all
  photos (Sections 4.1.4–4.1.5).
- Design variations: linear vs non-linear reliability model, and features vs scores only (Section 2.1).
- A post-hoc diagnosis of the negative result: GSD vs our photos in accuracy, confidence and feature space, a
  near-duplicate control, an item-by-item hand vs bag comparison, and the baseline scored on the same GSD folds as the
  learned models (Section 4.1.6).

---

## 5. Video

**Video link (publicly viewable):** [VIDEO URL — to be inserted]

---

## 6. Acknowledgments / Attribution

### 6.1 Link to your code

- **Repository:** <https://github.com/tejas-jaggi/VisionGuard>.
- **Commits:** classifier training and the photo-list export ran at commit `caf2716d5ca9d03f64aee791be5a5c81d9708434`.
  Both inference runs, reliability training and the final evaluation ran at commit
  [`9ad380bad8c3b2b1a7af4821d89ea211771d583d`](https://github.com/tejas-jaggi/VisionGuard/commit/9ad380bad8c3b2b1a7af4821d89ea211771d583d),
  a later commit that adds the inference configurations. Every final run recorded no uncommitted changes. This report
  and the data card were added to the repository after these runs.

| Stage | Run ID | Commit |
|---|---|---|
| Classifier training | `clf-20261212-215333-db10` | `caf2716` |
| Photo-list export | `col-20261212-223438-b5e9` | `caf2716` |
| GSD test inference | `inf-20261212-224802-ea02` | `9ad380b` |
| Our-photo inference | `inf-20261212-224855-f925` | `9ad380b` |
| Reliability training | `rel-20261212-231413-4579` | `9ad380b` |
| Final evaluation (run once) | `eval-20261212-232654-12fd` | `9ad380b` |

- **Software:** Python 3.12, PyTorch 2.14.1 and torchvision 0.29.1 (run on the CPU), scikit-learn 1.9.1, NumPy 2.5.4,
  matplotlib 3.11.2.
- **Post-hoc analysis (Section 4.1.6):** read-only scripts kept with our restricted data, because they read the private
  photo list.

### 6.2 Link to your data

- Training data: GroceryStoreDataset [1], <https://github.com/marcusklasson/GroceryStoreDataset>.
- Our photos: restricted (not publicly distributed); described in the data card,
  <https://github.com/tejas-jaggi/VisionGuard/blob/main/DATA_CARD.md>, and in Section 3.

### 6.3 External citations or resources

The ResNet-18 architecture [2], with ImageNet-pretrained weights from torchvision; GroceryStoreDataset [1]; selective prediction and
risk–coverage curves [3]; scikit-learn [4]. Full references are listed below.

### 6.4 Group member contributions

All three members contributed **roughly equally** overall. Responsibilities differed; the main areas, from our project
records, were:

| Member | Main contributions |
|---|---|
| Tejas Jaggi | Project lead and approvals; repository foundations (data formats, validators, run manifests); the ResNet-18 classifier and inference; integrating the code; the December 12 photo session and label checks of the December 8 photos; running the final pipeline; the post-hoc analysis; Gradescope submission |
| Hriday Agarwal | Collection tooling (manifest validator and photo exporter); the December 8 photo session; label checks of the December 12 photos |
| Aditya Dilip | The reliability predictors (confidence baseline, logistic regression, MLP) and their configuration; the evaluation code (thresholds, AURC/AUROC, the paired bootstrap, tables and figures); video assembly |

### 6.5 Acknowledgements

- We thank the CS 441 course staff, and our proposal reviewer for the feedback that shaped the reliability training
  data and the separate reporting of unfamiliar items.
- We thank the store for allowing us to take photos.
- The GroceryStoreDataset authors made the training data available [1].

### 6.6 Use of AI tools

We used two AI assistants. **Claude Code** (Anthropic) helped write, test and review code, run data-processing and
analysis scripts, and draft and edit this report and the repository documentation. **ChatGPT** (OpenAI) was used in
project planning, in technical discussions and explanations of our methods and results, to review project materials,
and to help prepare and edit this report. All numbers come from our own pipeline runs, and the team reviewed the text
and is responsible for it. The team is creating the slides and video without AI, as the course requires.

## References

[1] M. Klasson, C. Zhang, H. Kjellström. *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels.*
IEEE Winter Conference on Applications of Computer Vision (WACV), 2019. <https://github.com/marcusklasson/GroceryStoreDataset>

[2] K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR, 2016.

[3] Y. Geifman, R. El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS, 2017.

[4] F. Pedregosa et al. *Scikit-learn: Machine Learning in Python.* JMLR 12, 2011.
