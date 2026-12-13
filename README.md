# VisionGuard

VisionGuard is a CS 441 (Fall 2026) final project. It classifies grocery items in photos and decides, for each
prediction, whether it is reliable enough to accept automatically or should be sent to a person for review. The
question it tests: **do learned reliability models pick out wrong predictions better than the classifier's own
confidence?**

**Status: complete.** All models are trained and the final evaluation has been run once. The report is
[`report/FINAL_REPORT.md`](report/FINAL_REPORT.md); the team photo test set is described in [`DATA_CARD.md`](DATA_CARD.md).

## How it works

```
photo ──► ResNet-18 classifier ──► predicted category, 22 softmax scores, 512 image features
                                          │
                 reliability score (0–1, higher = more likely correct) from one of:
                   • baseline: the classifier's top softmax probability
                   • logistic regression on scores + features
                   • small MLP on scores + features
                   • logistic regression on scores only (exploratory ablation)
                                          │
                     score ≥ threshold ──► accept    otherwise ──► human review
```

- **Classifier:** ImageNet-pretrained ResNet-18, fully fine-tuned on the 22 categories of `K22-v1` using the
  GroceryStoreDataset (GSD) train split (782 images); checkpoint chosen on the GSD val split (94 images, 19 of the 22
  categories).
- **Reliability models:** trained on the classifier's predictions for the GSD test photos of our 22 categories
  (764 rows: 658 correct, 106 wrong), which the classifier never trained on. Hyperparameters were chosen by 5-fold
  cross-validation (seed 0), stratified by correct/wrong; the folds are row-based, not grouped by physical object.
- **Thresholds:** chosen on the team's development photos only, then applied once, unchanged, to the final photos.
- **Final evaluation:** on photos the team collected itself (not GSD): risk–coverage curves and AURC, error-detection
  AUROC, and approximate paired-item bootstrap intervals (10,000 resamples, seed 0). Known categories, grocery items
  outside the list and non-food objects are reported separately.

## Results (final evaluation `eval-20261212-232654-12fd`)

| Method | AURC ↓ | Error-detection AUROC ↑ |
|---|---|---|
| Baseline (confidence) | 0.557 | 0.722 |
| MLP, scores + features | 0.599 | 0.503 |
| LR, scores + features | 0.640 | 0.455 |
| LR, scores only | 0.732 | 0.351 |

On the 36 final photos of known items (18 items), the learned models did not beat plain confidence, and all three
planned comparison intervals include zero. The classifier was correct on 86% of GSD test photos (658/764) but on 33% of
the team's final known-item photos (12/36). No method met the proposal's target of 95% accuracy at 80% coverage. See
the report for the full results, limitations and a post-hoc analysis.

| Stage | Run ID | Commit |
|---|---|---|
| Classifier training | `clf-20261212-215333-db10` | `caf2716d5ca9d03f64aee791be5a5c81d9708434` |
| Photo-list export | `col-20261212-223438-b5e9` | `caf2716d5ca9d03f64aee791be5a5c81d9708434` |
| GSD test inference | `inf-20261212-224802-ea02` | `9ad380bad8c3b2b1a7af4821d89ea211771d583d` |
| Team-photo inference | `inf-20261212-224855-f925` | `9ad380bad8c3b2b1a7af4821d89ea211771d583d` |
| Reliability training | `rel-20261212-231413-4579` | `9ad380bad8c3b2b1a7af4821d89ea211771d583d` |
| Final evaluation | `eval-20261212-232654-12fd` | `9ad380bad8c3b2b1a7af4821d89ea211771d583d` |

Run outputs (checkpoints, predictions, scores, tables) are not in Git; see "Data location" below.

## What is in this repository, and what is not

| Kept in Git (public) | Kept out of Git (private or restricted) |
|---|---|
| Source code, validators and tests | GSD archive and images |
| Data-format specifications (`contracts/`) | Team photographs and collection manifests |
| Configuration files and category lists (`configs/`) | Photo exports (`team_images.csv`) and other collection records |
| The synthetic-fixture generator (`fixtures/`) | Run outputs, arrays (`.npz`) and model checkpoints |
| The report, its figures and the data card | Post-hoc analysis scripts (they read the private photo list) |

## Repository layout

| Path | Contents |
|---|---|
| `src/foundation/` | Shared helpers, including the run-manifest helper every stage uses |
| `src/classifier/` | GSD loader (`gsd.py`), training (`train.py`), inference (`infer.py`), provenance checks, contract-1 writer |
| `src/collection/` | Manifest validator (`validate_manifest.py`) and photo-list exporter (`export_team_images.py`) |
| `src/reliability/` | Reliability methods and the reliability run (`run_reliability.py`); see its `README.md` |
| `src/evaluation/` | Thresholds, metrics, bootstrap comparisons, figures and the evaluation run (`run_evaluation.py`); see its `README.md` |
| `contracts/` | Machine-readable specifications of the four data formats passed between stages |
| `validators/` | One validator per data format (`validate_c1.py` … `validate_c4.py`); exit 0 = pass, 1 = fail |
| `configs/` | Category lists, and the classifier, inference, collection, reliability and evaluation configurations used for the final runs |
| `fixtures/`, `tests/` | Synthetic test-data generator, unit tests and the interface gate |
| `report/` | `FINAL_REPORT.md` and `figures/` |
| `DATA_CARD.md` | Description of the restricted team photo test set |

## Setup

Python 3.12. `requirements.txt` pins the shared packages; `requirements-classifier.txt` adds PyTorch and torchvision.

```
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-classifier.txt --index-url https://download.pytorch.org/whl/cpu
```

The final runs used PyTorch 2.14.1 and torchvision 0.29.1 (CUDA 12.6 build, run on the CPU).

## Data location: `VG_DATA_ROOT`

Datasets, team photos and all run outputs live in a folder **outside this repository**, named by the `VG_DATA_ROOT`
environment variable. Each run writes a new folder `VG_DATA_ROOT/outputs/<stage>/<run_id>/` with a `run_manifest.json`
recording the commit, whether the code had uncommitted changes, the configuration, the seeds and the SHA-256 of every
input and output. Runs made from uncommitted code were not used for final results.

```
# Windows PowerShell
$env:VG_DATA_ROOT = "D:\path\outside\this\repo"
# macOS / Linux
export VG_DATA_ROOT="/path/outside/this/repo"
```

## Reproducing the pipeline

The classifier config expects `VG_DATA_ROOT/datasets/GroceryStoreDataset-master.zip` and the torchvision ImageNet
weights `VG_DATA_ROOT/weights/resnet18-f37072fd.pth`. Every new run gets a new run ID, so the inference configs must
name the classifier run (and photo export) you produced; the committed configs name the final runs.

```
# 1. Train the classifier (GSD train; checkpoint chosen on GSD val)
python src/classifier/train.py --config configs/classifier/clf-k22v1-resnet18-v1.json

# 2. Predict on GSD test (training rows for the reliability models)
python src/classifier/infer.py --config configs/inference/inf-gsdtest-clf-20261212-215333-db10.json

# 3. Team photos (restricted data): validate the manifest, export the photo list, predict
python src/collection/validate_manifest.py <manifest.csv>
python src/collection/export_team_images.py <manifest.csv>
python src/classifier/infer.py --config configs/inference/inf-team-col-20261212-223438-b5e9.json

# 4. Reliability models: trained on the GSD test run, scoring the team-photo run
python src/reliability/run_reliability.py --scored-inference-run <team_inf_run_id> --training-inference-run <gsd_inf_run_id>

# 5. Final evaluation and its completeness check
python src/evaluation/run_evaluation.py --reliability-run <rel_run_id>
python src/evaluation/completeness.py "$VG_DATA_ROOT/outputs/evaluation/<eval_run_id>"
```

Each data format can be checked on its own, for example
`python validators/validate_c4.py "$VG_DATA_ROOT/outputs/<stage>/<run_id>/run_manifest.json"`.
Steps 3–5 need the team photos, which are restricted (see `DATA_CARD.md`).

## Tests

All tests use synthetic data only. From the repository root:

```
python -m unittest discover -s tests -p "test_*.py"

# interface gate: generate the synthetic fixtures once (the folder must not exist yet), then run the gate
python fixtures/make_fixtures.py --out "<VG_DATA_ROOT>/fixtures/interface_gate"
python tests/run_gate.py --fixtures-root "<VG_DATA_ROOT>/fixtures/interface_gate"
```

Tests that need PyTorch are skipped, and reported as skipped, when it is not installed. Optional privacy scan: set
`VG_PRIVATE_TERMS` to a comma-separated list of terms that must never appear in the repository, then run the tests.

## Data and privacy

- **Team-collected photos and item-level records are not included in this public repository.** This covers the
  model photos, original camera files, collection manifests, the photo list and per-photo predictions. `.gitignore`
  blocks this material; never override it with `git add -f`.
- The model photos are checked automatically for location metadata as part of validation (`DATA_CARD.md`).
- What the restricted test set contains, and how it was collected and labelled, is described in `DATA_CARD.md`.

## GroceryStoreDataset

- Source: <https://github.com/marcusklasson/GroceryStoreDataset> (commit `fc80ba90f803d79d0383df52c5a4ac5de99ff6fc`).
- **This repository does not contain or redistribute any GSD images.** The dataset's `LICENSE` is an MIT licence for
  "the Software" and does not explicitly address the images, so we do not redistribute them.
- Citation requested by the dataset authors:

```
@inproceedings{klasson2019hierarchical,
  title={A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels},
  author={Klasson, Marcus and Zhang, Cheng and Kjellstr{\"o}m, Hedvig},
  booktitle={IEEE Winter Conference on Applications of Computer Vision (WACV)},
  year={2019}
}
```

## Team

Tejas Jaggi, Hriday Agarwal and Aditya Dilip (equal contributions). See the report for details.
