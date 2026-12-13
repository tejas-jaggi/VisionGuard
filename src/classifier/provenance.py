"""A2/A3: exact training-set and selection-set provenance for classifier runs (no PyTorch needed).

Implemented schema for the classifier run manifest's `training_set`. It is the PROPOSED answer to open decision
O-1 and still awaits the project lead's formal approval (the decision register lists O-1 as open); if it is changed,
this module, classifier.train and their tests change with it:
    {
      "splits": ["gsd_train"],
      "category_list_id": "K37-draft",
      "category_list_sha256": "<sha256 of the category file bytes the class order was read from>",
      "image_list": {"path": "outputs/classifier/<run_id>/training_images.csv", "sha256": "<sha256>"},
      "image_count": 1328,
      "folds": {"fold_file": {"path": "<under VG_DATA_ROOT>", "sha256": "..."}, "train_folds": [0, 1]},   # fold runs only
      "selection_set": {"splits": ["gsd_val"], "purposes": ["checkpoint_selection"],                      # only if used
                        "image_list": {"path": ".../selection_images.csv", "sha256": "..."}, "image_count": 158}
    }
Keys that do not apply are omitted, never null. Both image lists have columns image_id,split,class_name in
the exact order used by the pipeline, and each is also a hashed output in the manifest (same sha256).
`selection_set` is nested in `training_set` because the run-manifest field list is frozen (FZ-14/FZ-15) and the
helper refuses unknown top-level fields; its images are NOT training images and never mark
in_classifier_training=true."""
import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

from classifier.config import MAX_FOLD, PURPOSES
from classifier.gsd import GSDError, GSDSource, load_category_list, load_classes, load_split, select_training_images
from foundation import common as cm

IMAGE_LIST_COLUMNS = ["image_id", "split", "class_name"]
TRAINING_LIST = "training_images.csv"
SELECTION_LIST = "selection_images.csv"
CHECKPOINT = "checkpoint.pt"
FOLD_COLUMNS = ["image_id", "fold"]
_FOLD_RE = re.compile(r"0|[1-9][0-9]*", re.ASCII)


class ProvenanceError(ValueError):
    """Training or selection provenance is missing, inconsistent or unsafe."""


@dataclass(frozen=True)
class TrainingPlan:
    config: dict
    gsd_path: Path                                      # absolute path of the dataset (inside VG_DATA_ROOT)
    category: object                                    # classifier.gsd.CategoryList (with sha256)
    training_images: tuple                              # GSDImage, exact training order
    selection_images: tuple                             # GSDImage, empty when no selection set
    fold_file_sha256: str = ""
    gsd_sha256: str = ""                                # hash of the dataset ZIP the image lists were built from


def image_list_bytes(images):
    """CSV bytes (UTF-8, LF) of image_id,split,class_name in the given order."""
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(IMAGE_LIST_COLUMNS)
    w.writerows((img.image_id, img.split, img.class_name) for img in images)
    return buf.getvalue().encode("utf-8")


def _read_fold_file(data_root, fold_cfg):
    """Return ({image_id: fold} in file order, sha256 of the bytes read). Every row must be well formed."""
    path = cm.resolve_inside(data_root, fold_cfg["fold_file"])
    try:
        data = path.read_bytes()
    except OSError as ex:
        raise ProvenanceError(f"cannot read fold file {fold_cfg['fold_file']}: {ex}") from None
    rd = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if rd.fieldnames != FOLD_COLUMNS:
        raise ProvenanceError(f"fold file columns must be exactly {','.join(FOLD_COLUMNS)}")
    assignment = {}
    for r in rd:
        fold = r.get("fold")
        if None in r or not r["image_id"] or not isinstance(fold, str) or not _FOLD_RE.fullmatch(fold) \
                or int(fold) > MAX_FOLD:
            raise ProvenanceError(f"fold file row {rd.line_num}: needs an image_id and a fold written as a plain "
                                  f"non-negative decimal integer 0..{MAX_FOLD} (no sign, spaces or leading zeros)")
        if r["image_id"] in assignment:
            raise ProvenanceError(f"fold file lists {r['image_id']} more than once")
        assignment[r["image_id"]] = int(fold)
    return assignment, hashlib.sha256(data).hexdigest()


def _fold_subset(assignment, eligible, fold_cfg, splits):
    """Check the whole fold file against the eligible images, then return the image IDs of the folds trained on.

    Every row is checked, not only the rows of the folds used by this run, and the file must assign every
    eligible training image: cross-fitting needs each image to fall in exactly one fold, so that each image's
    prediction can come from a model that never trained on it. How folds are formed (PV-10) is not decided here."""
    ids = {img.image_id for img in eligible}
    bad = [i for i in assignment if i not in ids]
    if bad:
        raise ProvenanceError(f"{len(bad)} fold-file image(s) are not eligible training images (in-list images of "
                              f"{', '.join(splits)}); every row is checked, including folds not trained on: {bad[:20]}")
    missing = [img.image_id for img in eligible if img.image_id not in assignment]
    if missing:
        raise ProvenanceError(f"the fold file does not assign {len(missing)} eligible training image(s) to a fold: "
                              f"{missing[:20]}")
    absent = sorted(set(fold_cfg["train_folds"]) - set(assignment.values()))
    if absent:
        raise ProvenanceError(f"train_folds lists fold {', fold '.join(map(str, absent))}, which the fold file does not contain")
    return [i for i, k in assignment.items() if k in fold_cfg["train_folds"]]


def plan_training(config, data_root, config_root):
    """Select the exact training and selection images for a validated config. Raises ProvenanceError."""
    try:
        gsd_path = cm.resolve_inside(data_root, config["dataset"]["gsd_path"])
        if not gsd_path.is_file():                      # a run input is a hashed file, so a folder cannot be recorded
            raise ProvenanceError(f"dataset.gsd_path must be the dataset ZIP file under VG_DATA_ROOT "
                                  f"({config['dataset']['gsd_path']} is not a file)")
        gsd_sha256 = cm.sha256_file(gsd_path)
        with GSDSource(gsd_path) as src:
            classes = load_classes(src)
            sel = config.get("selection")
            needed = list(config["training"]["splits"]) + (list(sel["splits"]) if sel else [])
            images = {s: load_split(src, s, classes) for s in needed}
        category = load_category_list(config_root, config["category_list_id"], classes)
        splits, subset, fold_sha = config["training"]["splits"], None, ""
        if config["training"].get("fold") is not None:
            assignment, fold_sha = _read_fold_file(data_root, config["training"]["fold"])
            subset = _fold_subset(assignment, select_training_images(images, category, splits),
                                  config["training"]["fold"], splits)
        training = select_training_images(images, category, splits, subset=subset)
        selection = select_training_images(images, category, sel["splits"]) if sel else []
    except (GSDError, ValueError, OSError) as ex:        # GSDError is a ValueError; resolve_inside raises ValueError
        raise ProvenanceError(str(ex)) from None
    if not training:
        raise ProvenanceError("the training set is empty")
    overlap = {i.image_id for i in training} & {i.image_id for i in selection}
    if overlap:
        raise ProvenanceError(f"{len(overlap)} image(s) are in both the training and selection sets")
    if sel and not selection:
        raise ProvenanceError("the selection set is empty")
    return TrainingPlan(config, gsd_path, category, tuple(training), tuple(selection), fold_sha, gsd_sha256)


def training_set_record(plan, run_id):
    """The manifest `training_set` object for a run (image-list hashes computed from the exact bytes written)."""
    folder = f"outputs/classifier/{run_id}"
    rec = {"splits": list(plan.config["training"]["splits"]),
           "category_list_id": plan.category.list_id,
           "category_list_sha256": plan.category.sha256,
           "image_list": {"path": f"{folder}/{TRAINING_LIST}",
                          "sha256": hashlib.sha256(image_list_bytes(plan.training_images)).hexdigest()},
           "image_count": len(plan.training_images)}
    fold = plan.config["training"].get("fold")
    if fold:
        rec["folds"] = {"fold_file": {"path": fold["fold_file"], "sha256": plan.fold_file_sha256},
                        "train_folds": list(fold["train_folds"])}
    sel = plan.config.get("selection")
    if sel:
        rec["selection_set"] = {"splits": list(sel["splits"]), "purposes": list(sel["purposes"]),
                                "image_list": {"path": f"{folder}/{SELECTION_LIST}",
                                               "sha256": hashlib.sha256(image_list_bytes(plan.selection_images)).hexdigest()},
                                "image_count": len(plan.selection_images)}
    return rec


def preprocess_id_conflicts(data_root, preprocess):
    """Classifier runs with status ok whose config used the same preprocess_id with a different preprocess block.

    Contract 1 carries only preprocess_id, so one ID must always mean one spec. Run folders without a manifest
    (runs still in progress) are not checked; a manifest that exists but cannot be read is an error, because it
    could hide a conflict."""
    root = Path(data_root) / "outputs" / "classifier"
    conflicts = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        path = d / "run_manifest.json"
        if not path.is_file():
            continue
        try:
            m = json.loads(path.read_bytes().decode("utf-8"))
        except (OSError, ValueError) as ex:
            raise ProvenanceError(f"cannot read outputs/classifier/{d.name}/run_manifest.json to check preprocess_id "
                                  f"reuse: {ex}") from None
        cfg = m.get("config") if isinstance(m, dict) else None
        other = cfg.get("preprocess") if isinstance(cfg, dict) else None
        if isinstance(other, dict) and m.get("status") == "ok" \
                and other.get("preprocess_id") == preprocess["preprocess_id"] and other != preprocess:
            conflicts.append(d.name)
    return conflicts


@dataclass(frozen=True)
class ClassifierRun:
    """A finished classifier run, verified for use by inference."""
    run_id: str
    checkpoint_path: str                                # relative to VG_DATA_ROOT
    checkpoint_sha256: str
    category_list_id: str
    category_list_sha256: str                           # pass to contract1.build_predictions
    category_names: tuple
    training_image_ids: tuple                           # exact order of training_images.csv
    training_list_path: str
    # Images used for model selection (checkpoint choice, early stopping or recorded hyperparameter comparison).
    # They are NOT training images (in_classifier_training stays false, contract 1), but they did influence the
    # checkpoint, so later stages can tell them apart. Empty when the run had no selection set.
    selection_image_ids: tuple = ()
    train_folds: object = None                          # tuple of fold numbers for a fold run, else None
    selection_list_path: str = ""                       # "" when the run had no selection set
    config_preprocess: object = None                    # the preprocess block of the run's recorded config
    config_fine_tune: object = None                     # model.fine_tune of the run's recorded config
    gsd_path: str = ""                                  # the dataset input the run recorded ("" if none)
    gsd_sha256: str = ""
    training_list_sha256: str = ""                      # hash of the list bytes training_image_ids were read from
    selection_list_sha256: str = ""


def _read_list(data_root, entry, outputs, what):
    if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
        raise ProvenanceError(f"{what} must be {{path, sha256}}")
    if outputs.get(entry["path"]) != entry["sha256"]:
        raise ProvenanceError(f"{what} {entry['path']} is not a run output with the same sha256")
    data = cm.resolve_inside(data_root, entry["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ProvenanceError(f"{what} {entry['path']} no longer matches its recorded sha256")
    rd = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    if rd.fieldnames != IMAGE_LIST_COLUMNS:
        raise ProvenanceError(f"{what} columns must be exactly {','.join(IMAGE_LIST_COLUMNS)}")
    return [r for r in rd]


def load_classifier_run(data_root, classifier_run_id, config_root):
    """Verify a classifier run and return its checkpoint and exact training-image list (for inference).

    Refuses runs that failed, were changed after writing, record inconsistent provenance, or whose category
    file has changed since training (the logits column order would no longer be known)."""
    prob = cm.run_id_problem(classifier_run_id, "classifier")
    if prob:
        raise ProvenanceError(prob)
    folder = f"outputs/classifier/{classifier_run_id}"
    try:
        m = json.loads(cm.resolve_inside(data_root, f"{folder}/run_manifest.json").read_bytes().decode("utf-8"))
    except (OSError, ValueError) as ex:
        raise ProvenanceError(f"cannot read the run manifest of {classifier_run_id}: {ex}") from None
    if not isinstance(m, dict) or m.get("stage") != "classifier" or m.get("run_id") != classifier_run_id:
        raise ProvenanceError(f"{folder}/run_manifest.json is not the manifest of classifier run {classifier_run_id}")
    if m.get("status") != "ok":
        raise ProvenanceError(f"classifier run {classifier_run_id} has status {m.get('status')!r}, not ok")
    entries = m.get("outputs")
    if not isinstance(entries, list) or not all(isinstance(e, dict) and isinstance(e.get("path"), str)
                                                and isinstance(e.get("sha256"), str) for e in entries):
        raise ProvenanceError(f"outputs of {classifier_run_id} must be a list of {{path, sha256}} strings")
    outputs = {e["path"]: e["sha256"] for e in entries}
    ts = m.get("training_set")
    required = {"splits", "category_list_id", "category_list_sha256", "image_list", "image_count"}
    if not isinstance(ts, dict) or not required <= set(ts) or set(ts) - required - {"folds", "selection_set"}:
        raise ProvenanceError(f"training_set must have exactly {sorted(required)} (+ folds, selection_set when used)")
    if ts["category_list_id"] != m.get("category_list_id"):
        raise ProvenanceError("training_set.category_list_id differs from the manifest's category_list_id")
    allowed = ("gsd_train", "gsd_val")
    if not _split_list(ts["splits"], allowed):
        raise ProvenanceError(f"training_set.splits {ts['splits']!r} must be a list from {list(allowed)}")
    sel = ts.get("selection_set")
    if "selection_set" in ts:
        if not isinstance(sel, dict) or set(sel) != {"splits", "purposes", "image_list", "image_count"}:
            raise ProvenanceError("selection_set must have exactly splits, purposes, image_list and image_count")
        if not _split_list(sel["splits"], allowed):
            raise ProvenanceError(f"selection_set.splits {sel['splits']!r} must be a list from {list(allowed)}")
        p = sel["purposes"]
        if not isinstance(p, list) or not p or len(set(map(str, p))) != len(p) \
                or not all(isinstance(x, str) and x in PURPOSES for x in p):
            raise ProvenanceError(f"selection_set.purposes {p!r} must be a non-empty list from {list(PURPOSES)}")
    if "folds" in ts:
        f = ts["folds"]
        ok = isinstance(f, dict) and set(f) == {"fold_file", "train_folds"} \
            and isinstance(f["fold_file"], dict) and set(f["fold_file"]) == {"path", "sha256"} \
            and isinstance(f["train_folds"], list) and bool(f["train_folds"]) \
            and all(isinstance(k, int) and not isinstance(k, bool) and k >= 0 for k in f["train_folds"]) \
            and len(set(f["train_folds"])) == len(f["train_folds"])
        if not ok:
            raise ProvenanceError("training_set.folds must be {fold_file: {path, sha256}, train_folds: [distinct ints >= 0]}")
        inputs = m.get("inputs")
        recorded = {(e.get("path"), e.get("sha256")) for e in inputs if isinstance(e, dict)} \
            if isinstance(inputs, list) else set()
        if (f["fold_file"]["path"], f["fold_file"]["sha256"]) not in recorded:
            raise ProvenanceError(f"fold file {f['fold_file']['path']!r} is not recorded as an input of "
                                  f"{classifier_run_id} with the sha256 given in training_set.folds")
    sel_rows = []
    try:
        rows = _read_list(data_root, ts["image_list"], outputs, "training_set.image_list")
        if sel is not None:
            sel_rows = _read_list(data_root, sel["image_list"], outputs, "selection_set.image_list")
            if len(sel_rows) != sel["image_count"] or any(r["split"] not in sel["splits"] for r in sel_rows):
                raise ProvenanceError("selection_set.image_count or splits disagree with the selection image list")
            if {r["image_id"] for r in sel_rows} & {r["image_id"] for r in rows}:
                raise ProvenanceError("an image is in both the training and selection lists")
    except (OSError, ValueError, UnicodeDecodeError, TypeError, AttributeError, KeyError) as ex:
        raise ProvenanceError(str(ex) if isinstance(ex, ProvenanceError) else f"malformed training provenance: {ex!r}") from None
    if len(rows) != ts["image_count"] or any(r["split"] not in ts["splits"] for r in rows):
        raise ProvenanceError("training_set.image_count or splits disagree with the training image list")
    try:
        category = load_category_list(config_root, ts["category_list_id"])
    except GSDError as ex:
        raise ProvenanceError(str(ex)) from None
    if category.sha256 != ts["category_list_sha256"]:
        raise ProvenanceError(f"category list {category.list_id} has changed since classifier run {classifier_run_id}")
    ckpt = f"{folder}/{CHECKPOINT}"
    if ckpt not in outputs:
        raise ProvenanceError(f"{ckpt} is not recorded as an output of {classifier_run_id}")
    for path, sha256 in outputs.items():                # every recorded output, the checkpoint included
        try:
            actual = cm.sha256_file(cm.resolve_inside(data_root, path))
        except (OSError, ValueError) as ex:
            raise ProvenanceError(f"cannot read {path}: {ex}") from None
        if actual != sha256:
            raise ProvenanceError(f"{path} no longer matches its recorded sha256")
    cfg = m.get("config") if isinstance(m.get("config"), dict) else {}
    dataset = cfg.get("dataset") if isinstance(cfg.get("dataset"), dict) else {}
    gsd_path = dataset.get("gsd_path") if isinstance(dataset.get("gsd_path"), str) else ""
    inputs = m.get("inputs") if isinstance(m.get("inputs"), list) else []
    gsd_hashes = [e.get("sha256") for e in inputs if isinstance(e, dict) and e.get("path") == gsd_path]
    if len(gsd_hashes) != 1 or not isinstance(gsd_hashes[0], str):  # GSD inference refuses a run without one
        gsd_path, gsd_hashes = "", [""]
    return ClassifierRun(classifier_run_id, ckpt, outputs[ckpt], category.list_id, category.sha256, category.names,
                         tuple(r["image_id"] for r in rows), ts["image_list"]["path"],
                         selection_image_ids=tuple(r["image_id"] for r in sel_rows),
                         train_folds=tuple(ts["folds"]["train_folds"]) if "folds" in ts else None,
                         selection_list_path=sel["image_list"]["path"] if sel is not None else "",
                         config_preprocess=cfg.get("preprocess"),
                         config_fine_tune=cfg["model"].get("fine_tune") if isinstance(cfg.get("model"), dict) else None,
                         gsd_path=gsd_path,
                         gsd_sha256=gsd_hashes[0], training_list_sha256=ts["image_list"]["sha256"],
                         selection_list_sha256=sel["image_list"]["sha256"] if sel is not None else "")


def _split_list(value, allowed):
    return isinstance(value, list) and bool(value) and all(isinstance(s, str) and s in allowed for s in value)
