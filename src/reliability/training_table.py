"""Training rows and targets for the trained reliability methods (logistic regression and the MLP).

Training rows come from an inference run over the GroceryStoreDataset test split, which the classifier never
trained on. Primary training rows: split gsd_test, in_classifier_training=false and label_kind=known.
Target: 1 if pred_label == true_label, else 0.

No leakage, proven before any training:
  * a selected row marked in_classifier_training=true stops the run (exit 1); it is never dropped silently;
  * the classifier run is verified with the classifier's own checker, classifier.provenance.load_classifier_run
    (status ok; the full training_set record of run_manifest.json, whose training_set.splits is the canonical
    list of training splits and may only name gsd_train/gsd_val, so never gsd_test; the selection_set's splits;
    the training and selection image lists and every recorded output hash; the category-list hash). A record
    that is missing, malformed or inconsistent stops the run: provenance that cannot be confirmed is a failure;
  * no training row's image may appear in the classifier's training or selection image list.
Labels of team_dev and team_final photos are never read here.

include_out_of_list=True adds the GroceryStoreDataset rows outside the category list, with target 0. It exists
only for an optional exploratory logistic-regression arm and is never used by a primary configuration."""

import numpy as np

from classifier import provenance

TRAIN_SPLIT = "gsd_test"


class LeakageError(RuntimeError):
    """A selected training row was, or may have been, used to train the classifier."""


def verify_classifier_run(data_root, classifier_run_id, config_root):
    """The classifier run, verified by classifier.provenance.load_classifier_run; LeakageError if it cannot be."""
    try:
        return provenance.load_classifier_run(data_root, classifier_run_id, config_root)
    except provenance.ProvenanceError as ex:
        raise LeakageError(f"classifier run {classifier_run_id}: {ex}; the classifier's training set cannot be "
                           f"confirmed") from None


def check_provenance(train_run, classifier_run):
    """Raise LeakageError unless `classifier_run` (from verify_classifier_run) produced `train_run`, every
    gsd_test row has in_classifier_training=false, and no gsd_test row is in the classifier's training or
    selection image list."""
    clf = train_run.classifier_run_id
    if classifier_run.run_id != clf:
        raise LeakageError(f"the classifier run verified ({classifier_run.run_id}) is not that of the training "
                           f"rows ({clf})")
    rows = [r for r in train_run.rows if r["split"] == TRAIN_SPLIT]
    leaked = [r["image_id"] for r in rows if r["in_classifier_training"] != "false"]
    if leaked:
        raise LeakageError(f"{len(leaked)} {TRAIN_SPLIT} row(s) are not marked in_classifier_training=false, "
                           f"e.g. {leaked[:3]}")
    for what, ids in (("training", classifier_run.training_image_ids),
                      ("selection", classifier_run.selection_image_ids)):
        listed = set(ids)
        hits = [r["image_id"] for r in rows if r["image_id"] in listed]
        if hits:
            raise LeakageError(f"{len(hits)} {TRAIN_SPLIT} row(s) are in the {what} image list of classifier run "
                               f"{clf}, e.g. {hits[:3]}")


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
