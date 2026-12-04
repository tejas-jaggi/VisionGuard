"""A2: classifier training configuration (configs/classifier/<name>.json).

Every value that is still a provisional project decision must be written in the config explicitly; nothing
here supplies a default for it:
- preprocessing (PV-8): "preprocess", every operation spelled out (see preprocess_problems for the steps and
  their order); the checkpoint keeps the block so inference rebuilds the identical transform;
- initial weights (ImageNet pretraining is [Proposed]): "model.initial_weights" = {"source": "none"} or
  {"source": "file", "path": <file under VG_DATA_ROOT>}. Weights are never downloaded;
- fine-tuning depth (PV-9): "model.fine_tune" = "full", "last_block" or "head_only";
- use of GSD validation for model selection (PV-11): "selection" is required; null = no data is used for model
  selection and the last epoch is kept, otherwise a block naming the splits, purposes and checkpoint rule;
- fold subsets (PV-10): "training.fold" is required; null = the whole split, otherwise a fold file and the folds
  to train on. The fold file (columns image_id,fold) must assign every eligible training image to exactly one
  fold, and every row must name an eligible training image, including rows of folds not trained on.

What each selection purpose does in a run:
- checkpoint_selection: with checkpoint_rule best_selection_accuracy, the checkpoint is the epoch with the highest
  selection accuracy (the first such epoch on ties);
- early_stopping: training stops after early_stopping_patience epochs in a row without a higher selection accuracy
  (with checkpoint_rule last_epoch, the last epoch run is kept, not the best one);
- hyperparameter_selection: recorded only. The run computes and logs selection accuracy per epoch
  (training_log.csv) so that people can compare runs; there is no automated hyperparameter search.

Example shape (values are placeholders, not decisions):
{
  "category_list_id": "K37-draft",
  "dataset": {"gsd_path": "datasets/GroceryStoreDataset-master.zip"},
  "training": {"splits": ["gsd_train"], "fold": null},
  "selection": {"splits": ["gsd_val"], "purposes": ["checkpoint_selection"], "checkpoint_rule": "best_selection_accuracy"},
  "model": {"architecture": "resnet18", "initial_weights": {"source": "none"}, "fine_tune": "full"},
  "preprocess": {"preprocess_id": "...", "exif_transpose": true,
                 "resize": {"shorter_side": 256, "interpolation": "bilinear"}, "crop": {"center": 224},
                 "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                 "train_augment": [{"op": "hflip", "p": 0.5}]},
  "optimizer": {"name": "sgd", "lr": 0.01, "momentum": 0.9, "weight_decay": 0.0001},
  "epochs": 10, "batch_size": 32, "seed": 0, "device": "cpu", "num_workers": 0, "deterministic": true
}"""
import hashlib
import json
import math
import numbers
import re
from pathlib import Path

from classifier.gsd import NEVER_TRAIN, SPLIT_FILES
from foundation import common as cm

# Operational bounds. They stop typos and runs that cannot work on the project hardware (laptop: 16 logical CPUs,
# 15.8 GiB RAM, RTX 3050 Ti Laptop GPU with 4 GB). They are sanity limits, NOT a guarantee that a value inside them
# fits or finishes: GPU memory and speed have not been measured (no GPU training has run). Evidence, measured on
# that laptop's CPU with synthetic tensors (PyTorch 2.14.1, ResNet-18, 37 classes, full fine-tuning):
# - training keeps about 52.6 MiB of activations per 224 x 224 image for the backward pass (62.1 MiB at 256 px,
#   184.4 MiB at 512 px), so MAX_BATCH_PIXELS = 64 x 224^2 pixels per batch is about 3.3 GiB of activations
#   before weights, gradients, optimizer state, cuDNN workspace and the CUDA context: already at the edge of a
#   4 GB card. Larger batches cannot fit there; smaller ones still need a GPU test. The rule applies on CPU too;
# - one forward + backward step of 32 images at 224 px took about 1.35 s on the CPU, so one epoch over the
#   1,328 in-list GSD training images is about a minute of compute. MAX_EPOCHS = 300 (more than three times the
#   90-epoch reference ResNet ImageNet schedule; about 5 hours on CPU) is a typo guard, not a recommendation;
# - MAX_BATCH = 256, the largest batch of the reference ResNet recipes; at 112 px it already uses the whole pixel
#   budget;
# - each DataLoader worker is a separate process that imports PyTorch: about 0.6 GiB resident (1.3 GiB committed)
#   each, so MAX_WORKERS = 8 (half the logical CPUs) bounds RAM to roughly 5 GiB of workers. Only 2 workers
#   have been tested;
# - MAX_SIDE = 1024 px: 4.6 times ResNet-18's usual 224 px input; at 1024 px one training image alone is an
#   estimated 1.1 GiB of activations;
# - fold numbers 0..99 (MAX_FOLD): each fold is a separate training run, and fold counts used for cross-fitting
#   are far smaller (the count itself is PV-10, not decided here);
# - seed: numpy's range 0..2**32 - 1 (np.random.seed refuses 2**32). Not a resource limit.
MAX_INT32 = 2 ** 31 - 1
MAX_EPOCHS = 300
MAX_BATCH = 256
MAX_WORKERS = 8
MAX_SIDE = 1024
MAX_FOLD = 99
MAX_BATCH_PIXELS = 64 * 224 * 224
INT_BOUNDS = {"epochs": (1, MAX_EPOCHS), "batch_size": (1, MAX_BATCH), "seed": (0, 2 ** 32 - 1),
              "num_workers": (0, MAX_WORKERS)}
FINE_TUNE = ("full", "last_block", "head_only")
PREPROCESS_SCHEMA = "vg-preprocess-1"                   # version of the preprocess block format (preprocess_problems)
PREPROCESS_KEYS = ["preprocess_id", "exif_transpose", "resize", "crop", "normalize", "train_augment"]
INTERPOLATIONS = ("nearest", "bilinear", "bicubic")
AUGMENT = ("hflip",)
PURPOSES = ("early_stopping", "checkpoint_selection", "hyperparameter_selection")
CHECKPOINT_RULES = ("last_epoch", "best_selection_accuracy")
OPTIMIZERS = ("sgd", "adam")
TOP_KEYS = {"category_list_id", "dataset", "training", "selection", "model", "preprocess", "optimizer",
            "epochs", "batch_size", "seed", "device", "num_workers", "deterministic"}


class ConfigError(ValueError):
    """The classifier config is missing a value or has an invalid one. `problems` lists each issue."""

    def __init__(self, message, problems=()):
        self.message, self.problems = message, list(problems)
        super().__init__("\n  ".join([message, *self.problems]))


def _int(v, lo=0, hi=MAX_INT32):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool) and lo <= v <= hi


def _num(v, lo=0.0, strict=False):
    if not isinstance(v, numbers.Real) or isinstance(v, bool):
        return False
    try:
        f = float(v)                                    # huge JSON integers do not fit a float
    except OverflowError:
        return False
    return math.isfinite(f) and (f > lo if strict else f >= lo)


def _str_list(v):
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def _keys(obj, where, required, optional=(), problems=None):
    if not isinstance(obj, dict):
        problems.append(f"{where} must be an object")
        return False
    problems += [f"{where}.{k} is required" for k in required if k not in obj]
    problems += [f"{where}.{k} is not a known setting" for k in sorted(set(obj) - set(required) - set(optional))]
    return True


def _splits(value, where, problems):
    if not isinstance(value, list) or not value or not all(isinstance(s, str) for s in value):
        problems.append(f"{where} must be a non-empty list of split names")
        return []
    if len(set(value)) != len(value):
        problems.append(f"{where} lists a split more than once")
    for s in value:
        if s in NEVER_TRAIN:
            problems.append(f"{where}: {s} must never be used for training or model selection")
        elif s not in SPLIT_FILES:
            problems.append(f"{where}: '{s}' is not a GroceryStoreDataset split (team and pilot photos are never used)")
    return value


def _data_path(value, where, problems):
    prob = cm.path_problem(value)
    if prob:
        problems.append(f"{where}: {prob} (paths are relative to VG_DATA_ROOT)")


def preprocess_problems(pre):
    """Problems with a preprocess block (PV-8), [] when it is complete. Used for configs and checkpoint metadata.

    Schema PREPROCESS_SCHEMA. Every setting that changes the model input is written out; nothing is left to a
    library default. Applied in this fixed order (classifier.train.make_transform):
      1. decode the image with Pillow;
      2. if exif_transpose: rotate/flip it as its EXIF orientation tag says (Pillow ImageOps.exif_transpose);
      3. convert to 8-bit RGB (Pillow convert("RGB"): palette images expanded, alpha dropped, greyscale copied to
         three channels);
      4. resize so the shorter side is resize.shorter_side, keeping the aspect ratio (longer side =
         int(shorter_side * long / short)), with resize.interpolation. Pillow does the resize and always
         antialiases bilinear and bicubic downscaling, so antialiasing is not a setting;
      5. crop the centre crop.center x crop.center square (offsets rounded as torchvision CenterCrop does);
      6. training only: each train_augment op in list order (hflip: mirror left-right with probability p);
      7. convert to a float32 tensor, channels first, values divided by 255 (range 0-1);
      8. if normalize is not null: (value - mean) / std per RGB channel."""
    problems = []
    if not _keys(pre, "preprocess", PREPROCESS_KEYS, problems=problems):
        return problems
    if not isinstance(pre.get("preprocess_id"), str) or not pre["preprocess_id"]:
        problems.append("preprocess.preprocess_id must be a non-empty string (PV-8; no default)")
    if "exif_transpose" in pre and not isinstance(pre["exif_transpose"], bool):
        problems.append("preprocess.exif_transpose must be true or false")
    side = None
    r = pre.get("resize")
    if "resize" in pre and _keys(r, "preprocess.resize", ["shorter_side", "interpolation"], problems=problems):
        if _int(r.get("shorter_side"), 1, MAX_SIDE):
            side = r["shorter_side"]
        elif "shorter_side" in r:
            problems.append(f"preprocess.resize.shorter_side must be an integer from 1 to {MAX_SIDE}")
        if "interpolation" in r and r["interpolation"] not in INTERPOLATIONS:
            problems.append(f"preprocess.resize.interpolation must be one of {list(INTERPOLATIONS)}")
    c = pre.get("crop")
    if "crop" in pre and _keys(c, "preprocess.crop", ["center"], problems=problems) and "center" in c:
        if not _int(c["center"], 1, side or MAX_SIDE):
            problems.append("preprocess.crop.center must be an integer from 1 to resize.shorter_side")
    n = pre.get("normalize")
    if n is not None and "normalize" in pre:
        triple = lambda v: isinstance(v, list) and len(v) == 3 and all(_num(x) for x in v)
        if not _keys(n, "preprocess.normalize", ["mean", "std"], problems=problems) or \
                not triple(n.get("mean")) or not all(x <= 1 for x in n["mean"]) or \
                not triple(n.get("std")) or not all(_num(x, strict=True) for x in n["std"]):
            problems.append("preprocess.normalize must be null or {mean: [3 numbers in 0-1], std: [3 numbers > 0]} "
                            "(RGB order, for values scaled to 0-1)")
    aug = pre.get("train_augment")
    ok = isinstance(aug, list) and all(isinstance(a, dict) and set(a) == {"op", "p"} and a["op"] in AUGMENT
                                       and _num(a["p"], strict=True) and a["p"] <= 1 for a in aug)
    if "train_augment" in pre and (not ok or len({a["op"] for a in aug}) != len(aug)):
        problems.append(f"preprocess.train_augment must be a list of {{op, p}} with op from {list(AUGMENT)} "
                        f"(each at most once) and 0 < p <= 1; [] means no augmentation")
    return problems


def validate_config(cfg):
    """Return the config unchanged, or raise ConfigError listing every problem."""
    problems = []
    if not _keys(cfg, "config", TOP_KEYS, problems=problems):
        raise ConfigError("invalid classifier config", problems)
    if not isinstance(cfg.get("category_list_id"), str) or not cm.LIST_ID_RE.match(cfg["category_list_id"]) \
            or ".." in cfg["category_list_id"]:
        problems.append("category_list_id must be a category list ID such as K37-draft")
    if _keys(cfg.get("dataset"), "dataset", ["gsd_path"], problems=problems) and "gsd_path" in cfg["dataset"]:
        _data_path(cfg["dataset"]["gsd_path"], "dataset.gsd_path", problems)

    train_splits = []
    tr = cfg.get("training")
    if _keys(tr, "training", ["splits", "fold"], problems=problems):
        train_splits = _splits(tr.get("splits"), "training.splits", problems)
        if tr.get("fold") is not None and _keys(tr["fold"], "training.fold", ["fold_file", "train_folds"], problems=problems):
            if "fold_file" in tr["fold"]:
                _data_path(tr["fold"]["fold_file"], "training.fold.fold_file", problems)
            folds = tr["fold"].get("train_folds")
            if not isinstance(folds, list) or not folds or not all(_int(f, 0, MAX_FOLD) for f in folds) \
                    or len(set(folds)) != len(folds):
                problems.append(f"training.fold.train_folds must be a non-empty list of distinct integers 0..{MAX_FOLD}")

    if cfg.get("selection") is not None:                # null = no data is used for model selection (PV-11)
        sel = cfg["selection"]
        if _keys(sel, "selection", ["splits", "purposes", "checkpoint_rule"], ["early_stopping_patience"], problems):
            sel_splits = _splits(sel.get("splits"), "selection.splits", problems)
            overlap = sorted(set(sel_splits) & set(train_splits))
            if overlap:
                problems.append(f"selection.splits must not overlap training.splits ({overlap})")
            purposes = sel.get("purposes")
            if not _str_list(purposes) or not purposes or not set(purposes) <= set(PURPOSES) \
                    or len(set(purposes)) != len(purposes):
                problems.append(f"selection.purposes must be a non-empty list from {list(PURPOSES)}")
                purposes = []
            if sel.get("checkpoint_rule") not in CHECKPOINT_RULES:
                problems.append(f"selection.checkpoint_rule must be one of {list(CHECKPOINT_RULES)}")
            elif (sel["checkpoint_rule"] == "best_selection_accuracy") != ("checkpoint_selection" in purposes):
                problems.append("selection.checkpoint_rule best_selection_accuracy goes with purpose checkpoint_selection")
            if ("early_stopping" in purposes) != ("early_stopping_patience" in sel):
                problems.append("selection.early_stopping_patience is required with (and only with) purpose early_stopping")
            elif "early_stopping_patience" in sel and not _int(sel["early_stopping_patience"], 1):
                problems.append("selection.early_stopping_patience must be a positive integer")
            elif "early_stopping_patience" in sel and _int(cfg.get("epochs"), 1) \
                    and sel["early_stopping_patience"] > cfg["epochs"] - 2:
                problems.append("selection.early_stopping_patience must be at most epochs - 2: epoch 1 always counts "
                                "as an improvement, so the earliest stop comes after epoch patience + 1, and a stop "
                                "after the last epoch would change nothing")

    model = cfg.get("model")
    if _keys(model, "model", ["architecture", "initial_weights", "fine_tune"], problems=problems):
        if model.get("architecture") != "resnet18":
            problems.append("model.architecture must be resnet18")
        if model.get("fine_tune") not in FINE_TUNE:
            problems.append(f"model.fine_tune must be one of {list(FINE_TUNE)} (PV-9; no default)")
        w = model.get("initial_weights")
        if isinstance(w, dict) and w.get("source") == "none" and set(w) == {"source"}:
            pass
        elif isinstance(w, dict) and w.get("source") == "file" and set(w) == {"source", "path"}:
            _data_path(w["path"], "model.initial_weights.path", problems)
        elif "initial_weights" in model:
            problems.append('model.initial_weights must be {"source": "none"} or {"source": "file", "path": ...}')

    problems += preprocess_problems(cfg.get("preprocess"))

    opt = cfg.get("optimizer")
    if isinstance(opt, dict) and opt.get("name") == "sgd":
        _keys(opt, "optimizer", ["name", "lr", "momentum", "weight_decay"], problems=problems)
        if not (_num(opt.get("momentum")) and opt.get("momentum") < 1):
            problems.append("optimizer.momentum must be in [0, 1)")
    elif isinstance(opt, dict) and opt.get("name") == "adam":
        _keys(opt, "optimizer", ["name", "lr", "weight_decay"], problems=problems)
    else:
        problems.append(f"optimizer.name must be one of {list(OPTIMIZERS)}")
    if isinstance(opt, dict) and opt.get("name") in OPTIMIZERS:
        if not _num(opt.get("lr"), strict=True):
            problems.append("optimizer.lr must be a positive number")
        if not _num(opt.get("weight_decay")):
            problems.append("optimizer.weight_decay must be a non-negative number")

    for key, (lo, hi) in INT_BOUNDS.items():
        if key in cfg and not _int(cfg[key], lo, hi):
            problems.append(f"{key} must be an integer from {lo} to {hi}")
    crop = cfg["preprocess"].get("crop") if isinstance(cfg.get("preprocess"), dict) else None
    if _int(cfg.get("batch_size"), 1, MAX_BATCH) and isinstance(crop, dict) and _int(crop.get("center"), 1, MAX_SIDE) \
            and cfg["batch_size"] * crop["center"] ** 2 > MAX_BATCH_PIXELS:
        problems.append(f"batch_size x crop.center^2 = {cfg['batch_size'] * crop['center'] ** 2} pixels per batch is more "
                        f"than {MAX_BATCH_PIXELS} (64 images of 224 x 224): the estimated training activations alone "
                        f"would not fit the 4 GB project GPU (see MAX_BATCH_PIXELS in classifier/config.py)")
    if "device" in cfg and cfg["device"] not in ("cpu", "cuda"):
        problems.append("device must be cpu or cuda")
    if "deterministic" in cfg and not isinstance(cfg["deterministic"], bool):
        problems.append("deterministic must be true or false")
    if problems:
        raise ConfigError(f"invalid classifier config: {len(problems)} problem(s)", problems)
    return cfg


def read_config(repo_root, config_path):
    """Read configs/classifier/<name>.json once; return (validated config, sha256 of the bytes read)."""
    cfg, sha256 = _read_json(repo_root, config_path, "configs/classifier/")
    return validate_config(cfg), sha256


def _read_json(repo_root, config_path, folder):
    prob = cm.path_problem(config_path) if isinstance(config_path, str) else "path must be a string"
    if prob or not config_path.startswith(folder) or not config_path.endswith(".json"):
        raise ConfigError(f"config path must be {folder}<name>.json ({prob or config_path})")
    try:
        data = cm.resolve_inside(repo_root, config_path).read_bytes()
        cfg = json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    except RecursionError:
        raise ConfigError(f"cannot read {config_path}: it is nested too deeply to parse") from None
    except (OSError, ValueError) as ex:
        raise ConfigError(f"cannot read {config_path}: {ex}") from None
    return cfg, hashlib.sha256(data).hexdigest()


# --- A3 inference configs (configs/inference/<name>.json) -------------------------------------------------------
# Example (placeholder values):
#   {"classifier_run_id": "clf-20261204-090000-0a01",
#    "input": {"source": "gsd", "splits": ["gsd_test"]},          or {"source": "team", "team_images":
#                                                                  "outputs/collection_export/<col_run_id>/team_images.csv"}
#    "batch_size": 32, "num_workers": 0, "device": "cpu"}
# There is no preprocessing setting: inference rebuilds the transform from the checkpoint metadata. GSD images are
# read from the dataset file the classifier run recorded (same sha256), every image of the listed splits, in index
# order (out-of-list classes included, with label_kind unfamiliar; whether B uses them is PV-6).
INFERENCE_KEYS = ["classifier_run_id", "input", "batch_size", "num_workers", "device"]
TEAM_IMAGES_RE = re.compile(r"outputs/collection_export/(col-[0-9]{8}-[0-9]{6}-[0-9a-f]{4})/team_images\.csv", re.ASCII)


def validate_inference_config(cfg):
    """Return the inference config unchanged, or raise ConfigError listing every problem."""
    problems = []
    if isinstance(cfg, dict) and "label_kind_approvals" in cfg:
        problems.append("label_kind_approvals: passing the label_kind review gate (FZ-12) with approval records is not "
                        "implemented; such a run stops at the gate and writes label_kind_changes.csv")
        cfg = {k: v for k, v in cfg.items() if k != "label_kind_approvals"}
    if not _keys(cfg, "inference config", INFERENCE_KEYS, problems=problems):
        raise ConfigError("invalid inference config", problems)
    if "classifier_run_id" in cfg and cm.run_id_problem(cfg["classifier_run_id"], "classifier"):
        problems.append(f"classifier_run_id: {cm.run_id_problem(cfg['classifier_run_id'], 'classifier')}")
    inp = cfg.get("input")
    source = inp.get("source") if isinstance(inp, dict) else None
    if source == "gsd" and _keys(inp, "input", ["source", "splits"], problems=problems):
        splits = inp.get("splits")
        if not isinstance(splits, list) or not splits or not all(isinstance(s, str) for s in splits):
            problems.append("input.splits must be a non-empty list of GroceryStoreDataset split names")
        else:
            if len(set(splits)) != len(splits):
                problems.append("input.splits lists a split more than once")
            problems += [f"input.splits: '{s}' is not a GroceryStoreDataset split (team photos come from a contract-3 "
                         f"export; pilot photos are never used)" for s in splits if s not in SPLIT_FILES]
    elif source == "team" and _keys(inp, "input", ["source", "team_images"], problems=problems):
        t = inp.get("team_images")
        if not isinstance(t, str) or cm.path_problem(t) or not TEAM_IMAGES_RE.fullmatch(t):
            problems.append("input.team_images must be outputs/collection_export/<col_run_id>/team_images.csv")
    elif "input" in cfg:
        problems.append("input.source must be gsd or team (input must be an object)")
    for key, (lo, hi) in {"batch_size": (1, MAX_BATCH), "num_workers": (0, MAX_WORKERS)}.items():
        if key in cfg and not _int(cfg[key], lo, hi):
            problems.append(f"{key} must be an integer from {lo} to {hi}")
    if "device" in cfg and cfg["device"] not in ("cpu", "cuda"):
        problems.append("device must be cpu or cuda")
    if problems:
        raise ConfigError(f"invalid inference config: {len(problems)} problem(s)", problems)
    return cfg


def read_inference_config(repo_root, config_path):
    """Read configs/inference/<name>.json once; return (validated config, sha256 of the bytes read)."""
    cfg, sha256 = _read_json(repo_root, config_path, "configs/inference/")
    return validate_inference_config(cfg), sha256


def _no_duplicate_keys(pairs):
    """json.loads would silently keep the last of two equal keys; a config must say each thing once."""
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"key '{k}' appears more than once in the same object")
        obj[k] = v
    return obj


def load_config(repo_root, config_path):
    """Read and validate configs/classifier/<name>.json (config_path relative to the repository)."""
    return read_config(repo_root, config_path)[0]
