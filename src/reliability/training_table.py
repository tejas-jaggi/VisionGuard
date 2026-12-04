"""Training rows and targets for the trained reliability methods (logistic regression and the MLP).

Training rows come from an inference run over the GroceryStoreDataset test split, which the classifier never
trained on. Primary training rows: split gsd_test, in_classifier_training=false and label_kind=known.
Target: 1 if pred_label == true_label, else 0.

No leakage, proven before any training:
  * a selected row marked in_classifier_training=true stops the run (exit 1); it is never dropped silently;
  * no gsd_test image may appear in the training set recorded by the classifier run
    (field training_set of outputs/classifier/<classifier_run_id>/run_manifest.json). If that record is
    missing or cannot be read, the run stops too: provenance that cannot be confirmed counts as a failure.
Labels of team_dev and team_final photos are never read here.

include_out_of_list=True adds the GroceryStoreDataset rows outside the category list, with target 0. It exists
only for an optional exploratory logistic-regression arm and is never used by a primary configuration."""
from pathlib import Path

import numpy as np

from foundation import common as cm

TRAIN_SPLIT = "gsd_test"
TRAINING_SPLITS_KEY = "splits"           # key of training_set that lists the classifier's training split(s)


class LeakageError(RuntimeError):
    """A selected training row was, or may have been, used to train the classifier."""


def classifier_manifest_path(data_root, classifier_run_id):
    return Path(data_root) / "outputs" / "classifier" / classifier_run_id / "run_manifest.json"


def load_classifier_manifest(data_root, classifier_run_id):
    """The classifier run's manifest; LeakageError if it cannot be read (provenance cannot be confirmed)."""
    if cm.run_id_problem(classifier_run_id, "classifier"):
        raise LeakageError(f"classifier_run_id {classifier_run_id!r} is not a classifier run ID")
    path = classifier_manifest_path(data_root, classifier_run_id)
    try:
        manifest = cm.load_json(path)
    except (OSError, ValueError) as ex:
        raise LeakageError(f"cannot read the classifier run manifest outputs/classifier/{classifier_run_id}/"
                           f"run_manifest.json ({ex}); the classifier's training set cannot be confirmed") from None
    if not isinstance(manifest, dict):
        raise LeakageError(f"the classifier run manifest of {classifier_run_id} is not a JSON object")
    return manifest


def check_provenance(train_run, classifier_manifest):
    """Raise LeakageError unless every gsd_test row of `train_run` has in_classifier_training=false and the
    classifier run that produced `train_run` recorded a training set without the gsd_test split."""
    clf = train_run.classifier_run_id
    if classifier_manifest.get("stage") != "classifier" or classifier_manifest.get("run_id") != clf:
        raise LeakageError(f"the classifier manifest read is not that of classifier run {clf}")
    if classifier_manifest.get("status") != "ok":
        raise LeakageError(f"classifier run {clf} has status {classifier_manifest.get('status')!r}, not ok")
    training_set = classifier_manifest.get("training_set")
    splits = training_set.get(TRAINING_SPLITS_KEY) if isinstance(training_set, dict) else None
    if not isinstance(splits, list) or not splits or not all(isinstance(s, str) for s in splits):
        raise LeakageError(f"classifier run {clf} does not record its training split(s) as a non-empty list "
                           f"training_set.{TRAINING_SPLITS_KEY}; cannot confirm that no {TRAIN_SPLIT} image "
                           f"trained the classifier")
    if TRAIN_SPLIT in splits:
        raise LeakageError(f"classifier run {clf} lists {TRAIN_SPLIT} in its training set {splits}")
    leaked = [r["image_id"] for r in train_run.rows
              if r["split"] == TRAIN_SPLIT and r["in_classifier_training"] != "false"]
    if leaked:
        raise LeakageError(f"{len(leaked)} {TRAIN_SPLIT} row(s) are not marked in_classifier_training=false, "
                           f"e.g. {leaked[:3]}")


def build_training_table(train_run, include_out_of_list=False):
    """Return (row_indices, targets): positions of the training rows in `train_run.rows` and an int array of
    0/1 targets (1 = the classifier's prediction is correct). Raise LeakageError, never drop the row, if a
    selected row is not marked in_classifier_training=false."""
    indices, targets = [], []
    for i, r in enumerate(train_run.rows):
        if r["split"] != TRAIN_SPLIT or (r["label_kind"] != "known" and not include_out_of_list):
            continue
        if r["in_classifier_training"] != "false":
            raise LeakageError(f"training row {r['image_id']} has in_classifier_training="
                               f"{r['in_classifier_training']!r}; refusing to train on it")
        indices.append(i)
        targets.append(1 if r["pred_label"] == r["true_label"] else 0)
    return np.array(indices, dtype=np.int64), np.array(targets, dtype=np.int64)


def describe(train_run, targets):
    """Counts for the run summary: how the training rows were selected from the training run."""
    rows = [r for r in train_run.rows if r["split"] == TRAIN_SPLIT]
    return {"inference_run_id": train_run.run_id,
            "rows_in_run": len(train_run.rows),
            f"{TRAIN_SPLIT}_rows": len(rows),
            f"{TRAIN_SPLIT}_out_of_list_rows_excluded": sum(r["label_kind"] != "known" for r in rows),
            "training_rows": int(len(targets)),
            "correct_predictions": int(np.sum(targets == 1)),
            "wrong_predictions": int(np.sum(targets == 0))}
