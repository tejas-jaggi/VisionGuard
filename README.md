# VisionGuard

VisionGuard is a proof-of-concept machine-learning project. It classifies grocery items in photographs and decides, for each prediction, whether it is reliable enough to accept automatically or should be sent to a person for review.

> **Status: early development.** No model has been trained and no results exist yet.

## How it works (planned)

```
photo ──► ResNet-18 classifier ──► predicted category, softmax scores, image features
                                          │
                 reliability score (0–1, higher = more likely correct) from one of:
                   • baseline: the classifier's top softmax probability
                   • logistic regression
                   • small MLP
                                          │
                     score ≥ threshold ──► accept    otherwise ──► human review
```

- The classifier is trained on the GroceryStoreDataset (GSD).
- The reliability predictors are trained only on images the classifier did not train on.
- Final evaluation uses separate photos collected by the team. GSD is never used for final evaluation.
- The main measure is selective risk versus coverage, supported by AUROC. Errors on known categories and photos of unfamiliar items are reported separately.
- Stages exchange data only through versioned file formats (CSV, NumPy `.npz`, JSON), and every run records a run manifest.

## What is in this repository, and what is not

| Kept in Git (public, versioned) | Kept out of Git (private, outside the repository or ignored) |
|---|---|
| Source code, validators and tests | Dataset archives and dataset images |
| Data-format specifications (`contracts/`) | Team photographs and photo folders |
| JSON configuration files (`configs/`) | Collection manifests and photo exports |
| Category lists (`configs/categories/`) | Approval records (`configs/approvals/`): only the folder placeholder is tracked |
| The synthetic-fixture generator (`fixtures/`) | Generated fixtures, run outputs, arrays (`.npz`) and model checkpoints |

A category list is never edited once it has been used: a changed list gets a new file with a new ID.

## Repository layout

| Path | Contents |
|---|---|
| `contracts/` | Machine-readable specifications of the four shared data formats (see `contracts/README.md`) |
| `validators/` | One validator per data format; exit code 0 = pass, 1 = fail |
| `src/foundation/` | Shared helpers, including the run-manifest helper every stage uses to record its runs |
| `fixtures/` | Generator for small **synthetic** test files (output goes under `VG_DATA_ROOT`, never into the repository) |
| `tests/` | Unit tests, the interface-gate specification (`interface_gate.json`) and the gate runner (`run_gate.py`) |
| `configs/` | JSON configuration files and category lists (`configs/categories/K37-draft.csv` is a draft) |
| `src/classifier/` | Classifier stage: GSD loader (`gsd.py`), training (`train.py`, configs in `configs/classifier/`), inference (`infer.py`, configs in `configs/inference/`), provenance, and the contract-1 writer |
| `src/reliability/`, `src/evaluation/`, `src/collection/` | Code for the other stages *(to be added)* |

## Setup

The team uses **Python 3.12**. `requirements.txt` pins the shared packages; `requirements-classifier.txt` adds PyTorch and torchvision, which only the classifier needs (see that file for the CUDA or CPU install command).

```
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
python -m pip install -r requirements.txt
# classifier work only (pick the index URL in requirements-classifier.txt):
python -m pip install -r requirements-classifier.txt --index-url https://download.pytorch.org/whl/cpu
```

Tests that need PyTorch are skipped, and reported as skipped, when it is not installed.

Classifier training configs go in `configs/classifier/` (none is committed yet). Every setting that is still a provisional project decision must be written in the config; nothing has a default. The `preprocess` block spells out each image operation (EXIF orientation, resize and interpolation, centre crop, normalization, training flips), and the checkpoint keeps it, so inference rebuilds the identical transform. A fold file must assign every eligible training image to one fold. The field-by-field rules are in `src/classifier/config.py`.

Inference configs go in `configs/inference/` (none is committed yet). One inference run uses one checkpoint from a verified classifier run (status ok, every recorded hash unchanged) on GSD splits or on a contract-3 `team_images.csv`, and writes contract 1 (`predictions.csv`, `arrays.npz`). The transform is rebuilt from the checkpoint, never from the inference config. Images the classifier used for model selection keep `in_classifier_training=false`; the classifier run lists them separately. If team rows would change `label_kind` under the classifier's category list, the run stops at the review gate and writes `label_kind_changes.csv` (reruns with approval records are not implemented yet).

Text files are stored and checked out with LF line endings on every operating system (see `.gitattributes`).

## Data location: `VG_DATA_ROOT`

Private data and everything generated by runs live in a folder **outside this repository**, named by the `VG_DATA_ROOT` environment variable. It holds three kinds of material:

- **Dataset assets:** the GroceryStoreDataset archive. Classifier training reads the ZIP itself (it is recorded and hashed as a run input); the read-only inventory tool `src/classifier/gsd.py` also accepts an extracted copy.
- **Collection data:** team photographs and collection manifests.
- **Generated run outputs:** photo exports, predictions, arrays, scores, model checkpoints and run manifests, under `VG_DATA_ROOT/outputs/<stage>/<run_id>/`.

Versioned configurations, data-format specifications and category lists stay in this repository, in Git.

Set the variable before running any script:

```
# Windows PowerShell (current session)
$env:VG_DATA_ROOT = "D:\path\outside\this\repo"

# macOS / Linux
export VG_DATA_ROOT="/path/outside/this/repo"
```

- Files record paths relative to `VG_DATA_ROOT` or to the repository, never absolute paths.
- Each run writes to its own new folder and never overwrites an earlier run.
- A local `.env` file is ignored by Git. Only a sanitized template named `.env.example` may be committed.

## Tests

All tests use synthetic data only. Run them from the repository root:

```
# unit and end-to-end tests (fixtures are generated in a temporary folder)
python -m unittest discover -s tests -p "test_*.py"

# interface gate: generate the synthetic fixtures once (the folder must not exist yet), then run the gate
python fixtures/make_fixtures.py --out "<VG_DATA_ROOT>/fixtures/interface_gate"
python tests/run_gate.py --fixtures-root "<VG_DATA_ROOT>/fixtures/interface_gate"
```

The fixture generator is deterministic: regenerating into a new folder gives byte-identical files. Without `--include-git`, the gate runner reports the repository ignore check (R-1) as `MANUAL_NOT_RUN`, and the gate is not passed until that check has been run.

Optional privacy scan: set `VG_PRIVATE_TERMS` in your local shell to a comma-separated list of terms that must never appear in the repository (for example names or account names), then run the unit tests. The terms are never stored in the repository; the scan is skipped when the variable is not set.

## Data and privacy

- `.gitignore` blocks the private material listed above; never override it with `git add -f`.
- Clear notebook outputs before committing a notebook: displayed images are embedded in the `.ipynb` file.
- Team photos exclude faces, screens, addresses and receipts. Project files record initials only.

## GroceryStoreDataset

- Source: <https://github.com/marcusklasson/GroceryStoreDataset> (commit `fc80ba90f803d79d0383df52c5a4ac5de99ff6fc`).
- **This repository does not contain or redistribute any GSD images.** The dataset's `LICENSE` is an MIT licence for "the Software" and does not explicitly address the images, so we do not redistribute them. Obtain the dataset from the source above.
- Citation requested by the dataset authors:

```
@inproceedings{klasson2019hierarchical,
  title={A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels},
  author={Klasson, Marcus and Zhang, Cheng and Kjellstr{\"o}m, Hedvig},
  booktitle={IEEE Winter Conference on Applications of Computer Vision (WACV)},
  year={2019}
}
```
