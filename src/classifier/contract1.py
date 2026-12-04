"""A3 groundwork: turn model outputs into contract-1 files (predictions.csv + arrays.npz).

This module needs only numpy: the inference script (classifier/infer.py, which needs PyTorch) computes logits
and features, then calls

    preds = build_predictions(records, logits, features, category_list_id=..., category_list_sha256=...,
                              config_root=REPO_ROOT,
                              inference_run_id=run.run_id, classifier_run_id=..., checkpoint_sha256=...,
                              preprocess_id=..., training_image_ids=...)
    write_predictions(run, preds)                   # inside `with Run.start("inference", ...) as run:`

The rules come from contract 1 (contracts/c1_predictions.json, frozen by FZ-10 to FZ-14):
- one file = one inference run = one checkpoint; key (inference_run_id, image_id);
- the class names and their order (= logits columns, FZ-11) are read from the category file
  configs/categories/<category_list_id>.csv, never taken from the caller;
- pred_label = list class at the largest logit; top1_prob = max softmax of the stored float32 logits;
- label_kind = known if and only if true_label is in the run's category list (FZ-12);
- in_classifier_training = true if and only if the image is in the classifier run's recorded training set
  (how that set is recorded in the clf run manifest is open decision O-1, so the caller passes the IDs);
  every training-set ID must be a GSD train/ or val/ index path, so GSD test or team images in the set are
  refused even when they are not predicted in this run (v0.6 A: never train on GSD test or team photos);
- every input rule of validators/validate_c1.py is applied before anything is written into a write-once run
  folder: required and blank fields, allowed splits and source/split agreement, label_kind_at_collection
  values, condition and unfamiliar codes from configs/collection/allowed_values.json, item and photo
  naming, K/U labels, key uniqueness, GSD-test leakage, physical-item separation, logits width, finite
  logits, feature columns, checkpoint hash and fold formats, a known category list, at least one row.
  tests/test_contract1_writer.py (ValidatorParityTest) checks each rule against the validator itself.
  Rules the writer cannot break by construction: one inference run, classifier run, checkpoint and list
  per file; label_kind, pred_label and top1_prob computed here; npz IDs equal to the CSV IDs;
- write_predictions also checks the run it writes into (stage, run IDs, category list) and that the
  checkpoint is recorded as exactly one run input under outputs/classifier/<classifier_run_id>/ (A-4);
- team rows: the provenance gate (FZ-12). Same list and a different kind is a hard failure. A different
  list with any kind change raises ProvenanceReviewRequired; the caller writes label_kind_changes.csv into
  the (failed) run folder with write_label_kind_changes(). Passing the gate with approval records on a
  rerun is not implemented yet (the writer is stricter than the validator here).
Run folders are write-once: contract-1 files are created exclusively and never replace existing files; if
writing or recording them fails, the files created and any partial output record are removed.
Known gap (validator, unchanged): validate_c1 does not read the manifest's `status`. If anything fails after
write_predictions inside the run block, the manifest says "failed" while the files remain, so call
write_predictions last and have consumers use only inference runs with status "ok"."""
import csv
import hashlib
import hmac
import io
import math
import numbers
import secrets
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from classifier.gsd import GSDError, load_category_list
from foundation import common as cm

COLUMNS = cm.contract_columns("c1_predictions", "predictions.csv")
LABEL_KIND_CHANGES_COLUMNS = ["image_id", "true_label", "from_list", "from_kind", "to_list", "to_kind"]
TEAM_FIELDS = ("physical_item_id", "category_list_id_at_collection", "label_kind_at_collection", "condition")
KINDS = ("known", "unfamiliar")
TRAINABLE_PREFIXES = ("train/", "val/")                 # GSD index folders a classifier may train on
MAX_LISTED = 20
_SEAL_KEY = secrets.token_bytes(32)                     # per process; never stored or written anywhere


class Contract1Error(ValueError):
    """The inputs cannot produce a valid contract-1 file. `problems` lists each issue."""

    def __init__(self, message, problems=()):
        self.message, self.problems = message, list(problems)
        super().__init__("\n  ".join([message, *self.problems]))


class ProvenanceReviewRequired(Contract1Error):
    """Team rows change label_kind under a different category list (FZ-12 review gate). See `changes`."""

    def __init__(self, changes):
        self.changes = changes
        super().__init__(f"{len(changes)} team row(s) change label_kind under the classifier's category list; "
                         f"write label_kind_changes.csv and stop for review")


@dataclass(frozen=True)
class ImageRecord:
    """One image to predict, with the contract-1 fields that do not come from the model."""
    image_id: str
    source: str                                         # gsd or team
    split: str
    true_label: str
    physical_item_id: str = ""
    category_list_id_at_collection: str = ""
    label_kind_at_collection: str = ""
    condition: str = ""

    @classmethod
    def from_gsd(cls, image):
        """From a classifier.gsd.GSDImage."""
        return cls(image.image_id, "gsd", image.split, image.class_name)

    @classmethod
    def from_team_row(cls, row):
        """From a contract-3 team_images.csv row (dict); collection fields are copied unchanged."""
        return cls(row["image_id"], "team", row["split"], row["true_label"],
                   *(row[f] for f in TEAM_FIELDS))


@dataclass(frozen=True)
class Predictions:
    """Built only by build_predictions. Rows and arrays are read-only, so they cannot change before writing."""
    inference_run_id: str
    classifier_run_id: str
    category_list_id: str
    checkpoint_sha256: str
    config_root: str                                    # resolved folder the category list was read from
    category_sha256: str                                # hash of configs/categories/<category_list_id>.csv
    rows: tuple                                         # read-only mappings with the contract-1 columns, as strings
    arrays: MappingProxyType                            # image_id, logits, features (read-only arrays)
    seal: str                                           # checked by write_predictions (see _seal)


def label_kind(true_label, category_names):
    return "known" if true_label in category_names else "unfamiliar"


def _identifier_problems(list_id, names, inference_run_id, classifier_run_id, checkpoint_sha256, preprocess_id, fold):
    problems = [p for p in (cm.run_id_problem(inference_run_id, "inference"),
                            cm.run_id_problem(classifier_run_id, "classifier")) if p]
    if not isinstance(checkpoint_sha256, str) or not cm.SHA256_RE.match(checkpoint_sha256):
        problems.append("checkpoint_sha256 must be 64 lowercase hex characters")
    if not isinstance(preprocess_id, str) or not preprocess_id:
        problems.append("preprocess_id must be a non-empty string")
    if not isinstance(list_id, str) or not cm.LIST_ID_RE.match(list_id) or ".." in list_id:
        problems.append(f"'{list_id}' is not a valid category_list_id")
    elif names is None:
        problems.append(f"category list '{list_id}' has no valid category file")
    if fold is not None and (isinstance(fold, bool) or not isinstance(fold, numbers.Integral) or fold < 0):
        problems.append("fold must be a non-negative integer or None")
    return problems


def _array_problems(records, logits, features, names):
    problems = []
    if not records:
        problems.append("no records: an inference run must predict at least one image")
    if logits.ndim != 2:
        problems.append("logits must be a 2-D array")
    elif names is not None and logits.shape[1] != len(names):
        problems.append(f"logits width {logits.shape[1]} != category list length {len(names)}")
    elif not np.isfinite(logits).all():
        problems.append("logits contain NaN or infinity")
    if features.ndim != 2 or features.shape[1] < 1:
        problems.append("features must be a 2-D array with at least one column")
    elif not np.isfinite(features).all():
        problems.append("features contain NaN or infinity")
    if logits.ndim == 2 and features.ndim == 2 and not len(records) == logits.shape[0] == features.shape[0]:
        problems.append(f"records, logits and features must have the same number of rows "
                        f"({len(records)}, {logits.shape[0]}, {features.shape[0]})")
    return problems


def _team_problems(n, r, conditions):
    """The validate_c1 per-row rules for team rows (kept in step with validators/validate_c1.py)."""
    problems = []
    if r.label_kind_at_collection not in KINDS:
        problems.append(f"record {n}: label_kind_at_collection '{r.label_kind_at_collection}' must be known or unfamiliar")
    if r.condition not in conditions:
        problems.append(f"record {n}: condition '{r.condition}' is not in the condition config")
    m = cm.ITEM_RE.match(r.physical_item_id)
    if not m:
        problems.append(f"record {n}: physical_item_id '{r.physical_item_id}' must look like C-K-BANA-01")
        return problems
    take = r.image_id.rsplit("_", 1)[-1]
    if not (r.image_id.startswith(f"{r.physical_item_id}_{r.condition}_") and take.isdigit() and int(take) >= 1):
        problems.append(f"record {n}: image_id '{r.image_id}' must be <physical_item_id>_<condition>_<take>")
    if m.group(1) == "K" and r.true_label.startswith("UNF:"):
        problems.append(f"record {n}: K item {r.physical_item_id} has unfamiliar label {r.true_label}")
    if m.group(1) == "U" and not cm.UNF_RE.match(r.true_label):
        problems.append(f"record {n}: U item {r.physical_item_id} needs a UNF:<code> label")
    return problems


def _record_problems(records, training, conditions, unf_codes):
    problems, seen, splits_of = [], set(), defaultdict(set)
    for n, r in enumerate(records, 1):
        if r.image_id in seen:
            problems.append(f"record {n}: duplicate image_id {r.image_id}")
        seen.add(r.image_id)
        if not r.image_id or not r.true_label:
            problems.append(f"record {n}: image_id and true_label are required")
        if r.split not in cm.SPLITS:
            problems.append(f"record {n}: split '{r.split}' is not allowed")
        elif r.source not in ("gsd", "team") or r.split.startswith("team") != (r.source == "team"):
            problems.append(f"record {n}: source '{r.source}' does not match split '{r.split}'")
        missing = [f for f in TEAM_FIELDS if not getattr(r, f)]
        if r.source == "team":
            problems += [f"record {n}: team row needs {f}" for f in missing]
            if not missing:
                problems += _team_problems(n, r, conditions)
                if r.split in cm.TEAM_SPLITS:
                    splits_of[r.physical_item_id].add(r.split)
        elif r.source == "gsd":
            problems += [f"record {n}: {f} must be blank for GSD rows" for f in TEAM_FIELDS if f not in missing]
        if r.true_label.startswith("UNF:"):
            unf = cm.UNF_RE.match(r.true_label)
            if not unf or unf.group(1) not in unf_codes:
                problems.append(f"record {n}: unfamiliar label '{r.true_label}' is not UNF:<code> with a configured code")
        if r.image_id in training:
            if r.split == "gsd_test":
                problems.append(f"record {n}: gsd_test image {r.image_id} is in the classifier training set")
            elif r.source == "team":
                problems.append(f"record {n}: team image {r.image_id} is in the classifier training set")
    problems += [f"physical item {item} appears in both team_dev and team_final"
                 for item, sp in sorted(splits_of.items()) if len(sp) > 1]
    return problems


def _training_ids(training_image_ids):
    """Check the recorded training set itself (not only the images predicted in this run)."""
    if isinstance(training_image_ids, (str, bytes)) or not hasattr(training_image_ids, "__iter__"):
        raise Contract1Error("training_image_ids must be a collection of image IDs, not a single string")
    try:
        ids, problems = set(training_image_ids), []
    except TypeError:
        raise Contract1Error("training_image_ids must be a collection of image IDs (strings)") from None
    for i in sorted(ids, key=str):
        if not isinstance(i, str) or cm.path_problem(i) or not i.endswith(".jpg"):
            problems.append(f"training set entry {i!r} is not a GSD train or val index path")
        elif i.startswith("test/"):
            problems.append(f"training set lists gsd_test image {i}; the classifier never trains on GSD test")
        elif not i.startswith(TRAINABLE_PREFIXES):
            problems.append(f"training set entry {i!r} is not a GSD train or val index path")
    if len(problems) > MAX_LISTED:
        problems = problems[:MAX_LISTED] + [f"... and {len(problems) - MAX_LISTED} more training set problems"]
    return ids, problems


def _readonly(array):
    a = np.array(array, dtype=np.float32 if array.dtype.kind == "f" else array.dtype, copy=True)
    a.flags.writeable = False
    return a


def _csv_bytes(columns, rows):
    buf = io.StringIO(newline="")                       # same format as foundation.common.write_csv
    writer = csv.DictWriter(buf, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _allowed_values(config_root):
    try:
        allowed = cm.load_json(Path(config_root) / "configs" / "collection" / "allowed_values.json")
    except (OSError, ValueError) as ex:
        raise Contract1Error(f"cannot read configs/collection/allowed_values.json: {ex}") from None
    return set(allowed.get("condition_codes", [])), set(allowed.get("unfamiliar_codes", []))


def build_predictions(records, logits, features, *, category_list_id, category_list_sha256, config_root,
                      inference_run_id, classifier_run_id, checkpoint_sha256, preprocess_id, training_image_ids,
                      fold=None):
    """Return Predictions for one inference run, or raise Contract1Error / ProvenanceReviewRequired.

    `config_root` holds configs/categories and configs/collection (normally the repository root).
    `category_list_sha256` is the hash the classifier run recorded (training_set.category_list_sha256, also
    classifier.provenance.ClassifierRun.category_list_sha256): the category file must still be exactly the file
    the classifier was trained with, so the logits columns get the right class names."""
    records = list(records)
    try:                                                # one byte snapshot: names and hash from the same read
        category = load_category_list(config_root, category_list_id)
        names, category_sha256 = list(category.names), category.sha256
    except GSDError:
        names, category_sha256 = None, None
    logits32 = np.asarray(logits, dtype=np.float32)
    features32 = np.asarray(features, dtype=np.float32)
    training, problems = _training_ids(training_image_ids)
    problems += _identifier_problems(category_list_id, names, inference_run_id, classifier_run_id,
                                     checkpoint_sha256, preprocess_id, fold)
    if names is not None and category_sha256 != category_list_sha256:
        problems.append(f"configs/categories/{category_list_id}.csv is not the category list the classifier was "
                        f"trained with (its sha256 differs from the classifier run's category_list_sha256)")
    problems += _array_problems(records, logits32, features32, names)
    problems += _record_problems(records, training, *_allowed_values(config_root))
    if problems:
        raise Contract1Error(f"cannot build contract 1 for {inference_run_id}: {len(problems)} problem(s)", problems)

    rows, changes = [], []
    for r, lg in zip(records, logits32):
        kind = label_kind(r.true_label, names)
        if r.source == "team":
            if r.category_list_id_at_collection == category_list_id:
                if kind != r.label_kind_at_collection:
                    problems.append(f"{r.image_id}: same list {category_list_id} but label_kind '{kind}' != "
                                    f"label_kind_at_collection '{r.label_kind_at_collection}' (bug or corruption)")
            elif kind != r.label_kind_at_collection:
                changes.append({"image_id": r.image_id, "true_label": r.true_label,
                                "from_list": r.category_list_id_at_collection, "from_kind": r.label_kind_at_collection,
                                "to_list": category_list_id, "to_kind": kind})
        top1 = cm.softmax_max(lg)
        if top1 is None or not math.isfinite(top1):
            problems.append(f"{r.image_id}: softmax is not finite")
            continue
        rows.append({"inference_run_id": inference_run_id, "classifier_run_id": classifier_run_id,
                     "image_id": r.image_id, "source": r.source, "split": r.split,
                     "physical_item_id": r.physical_item_id, "category_list_id": category_list_id,
                     "true_label": r.true_label, "label_kind": kind,
                     "category_list_id_at_collection": r.category_list_id_at_collection,
                     "label_kind_at_collection": r.label_kind_at_collection, "condition": r.condition,
                     "pred_label": names[int(np.argmax(lg))], "top1_prob": repr(top1),
                     "in_classifier_training": "true" if r.image_id in training else "false",
                     "fold": "" if fold is None else str(int(fold)), "preprocess_id": preprocess_id,
                     "checkpoint_sha256": checkpoint_sha256})
    if problems:
        raise Contract1Error(f"cannot build contract 1 for {inference_run_id}: {len(problems)} problem(s)", problems)
    if changes:
        raise ProvenanceReviewRequired(changes)
    arrays = MappingProxyType({"image_id": _readonly(np.array([r.image_id for r in records], dtype=str)),
                               "logits": _readonly(logits32), "features": _readonly(features32)})
    fields = dict(inference_run_id=inference_run_id, classifier_run_id=classifier_run_id,
                  category_list_id=category_list_id, checkpoint_sha256=checkpoint_sha256,
                  config_root=str(Path(config_root).resolve()), category_sha256=category_sha256,
                  rows=tuple(MappingProxyType(r) for r in rows), arrays=arrays)
    return Predictions(**fields, seal=_seal(**fields))


def _seal(*, inference_run_id, classifier_run_id, category_list_id, checkpoint_sha256, config_root,
          category_sha256, rows, arrays):
    """HMAC over every field, keyed with a secret that exists only in this process. A Predictions object that
    was built by hand, copied with changes, or whose arrays were altered after building does not match."""
    h = hmac.new(_SEAL_KEY, digestmod=hashlib.sha256)
    for value in (inference_run_id, classifier_run_id, category_list_id, checkpoint_sha256, config_root,
                  category_sha256):
        h.update(str(value).encode("utf-8") + b"\0")
    h.update(_csv_bytes(COLUMNS, rows))
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode("utf-8") + np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def write_predictions(run, predictions):
    """Write predictions.csv and arrays.npz into an inference run folder and record them as outputs.

    Call it as the last step inside `with Run.start("inference", ...) as run:`, after recording the checkpoint
    with run.add_input(). Refuses a finished run, a run carrying label_kind_approvals (not supported yet), and
    predictions built for another run, classifier run, category list or config root, or from a category file
    that has changed since. Files are created exclusively (an existing file raises FileExistsError); if writing
    or recording them fails, the files created here and any partial output record are removed."""
    if run.finished:
        raise ValueError("this run is already finished (its manifest is written); start a new inference run")
    fields = {k: v for k, v in vars(predictions).items() if k != "seal"}
    try:
        sealed = hmac.compare_digest(_seal(**fields), str(predictions.seal))
    except Exception:                                   # malformed fields cannot have a valid seal
        sealed = False
    if not sealed:
        raise ValueError("predictions were not built by build_predictions or have been changed since; build them again")
    expected = {"stage": ("inference", run.stage), "inference_run_id": (run.run_id, predictions.inference_run_id),
                "classifier_run_id": (run.base.get("classifier_run_id"), predictions.classifier_run_id),
                "category_list_id": (run.base.get("category_list_id"), predictions.category_list_id),
                "config root": (str(Path(run.repo_root).resolve()), predictions.config_root)}
    wrong = [f"{k}: run has {want!r}, predictions have {got!r}" for k, (want, got) in expected.items() if want != got]
    if run.base.get("label_kind_approvals"):
        wrong.append("label_kind_approvals: passing the provenance gate with approval records is not supported yet")
    category_file = Path(run.repo_root) / "configs" / "categories" / f"{predictions.category_list_id}.csv"
    if not category_file.is_file() or cm.sha256_file(category_file) != predictions.category_sha256:
        wrong.append(f"category list {predictions.category_list_id} has changed since the predictions were built")
    # A-4: exactly one run input under outputs/classifier/<classifier_run_id>/ is the checkpoint used.
    prefix = f"outputs/classifier/{predictions.classifier_run_id}/"
    hits = [i for i in run.inputs if i["path"].startswith(prefix) and i["sha256"] == predictions.checkpoint_sha256]
    if len(hits) != 1:
        wrong.append(f"checkpoint: record exactly one run input under {prefix} with sha256 = checkpoint_sha256 "
                     f"before writing predictions (found {len(hits)})")
    if wrong:
        raise ValueError("predictions do not belong to this run: " + "; ".join(wrong))
    targets = [Path(run.dir) / "predictions.csv", Path(run.dir) / "arrays.npz"]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise FileExistsError(f"{', '.join(existing)} already exist in {Path(run.dir).name}; run folders are write-once")
    csv_bytes = _csv_bytes(COLUMNS, predictions.rows)
    created, recorded = [], len(run.outputs)
    try:
        with open(targets[0], "xb") as fh:
            created.append(targets[0])
            fh.write(csv_bytes)
        with open(targets[1], "xb") as fh:
            created.append(targets[1])
            cm.save_npz(fh, **predictions.arrays)
        run.add_output("predictions.csv")
        run.add_output("arrays.npz")
    except BaseException as exc:
        # Leave no half-written or unrecorded contract-1 files behind, and no partial output record. Keep
        # cleaning up if one file cannot be removed (e.g. locked on Windows); the original error is re-raised.
        del run.outputs[recorded:]
        for p in created:
            try:
                p.unlink(missing_ok=True)
            except OSError as un:
                exc.add_note(f"could not remove {p.name} after the failure: {un}")
        raise


def write_label_kind_changes(run_dir, changes):
    """Write label_kind_changes.csv (the FZ-12 review list) into a failed run folder; never replaces a file."""
    path = Path(run_dir) / "label_kind_changes.csv"
    with open(path, "xb") as fh:
        fh.write(_csv_bytes(LABEL_KIND_CHANGES_COLUMNS, changes))
    return path
