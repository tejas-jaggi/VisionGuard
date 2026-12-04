"""A2: config-driven ResNet-18 training (a `clf` run). Needs PyTorch and torchvision.

    python src/classifier/train.py --config configs/classifier/<name>.json      (VG_DATA_ROOT must be set)

One run:
1. reads and validates the config (classifier.config; provisional values must be explicit there), refuses a
   preprocess_id that an earlier ok run used for a different preprocess block, and checks that any initial-weights
   file loads strictly into ResNet-18 (all before a run folder exists);
2. selects the exact training images (in-list images of the training splits, optionally one fold subset)
   and, only when the config has a "selection" block, the model-selection images (classifier.provenance);
3. starts a write-once run folder VG_DATA_ROOT/outputs/classifier/<run_id>/ through the run-manifest helper,
   writes training_images.csv (and selection_images.csv) there, and records the dataset, any initial-weights
   file and any fold file as inputs;
4. trains (a NaN or infinite training loss stops the run), keeps the last epoch or the best selection-accuracy
   epoch as the config says, checks that the dataset ZIP is unchanged, and only then writes checkpoint.pt
   (with the full preprocess block, so inference rebuilds the same transform) and training_log.csv exclusively
   into the run folder (never replacing a file);
5. leaves the block: the manifest is written with status ok, or failed if anything raised (a failed run has
   no checkpoint and no training log).
GSD test, team photos and pilot photos are never used. Nothing is written inside the repository.
num_workers > 0 has been tested on Windows (spawn, 2 workers) with synthetic data only."""
import argparse
import copy
import csv
import hashlib
import io
import os
import random
import sys
from pathlib import Path

if __package__ in (None, ""):                           # run as a script: make src/ importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                       # noqa: E402
import PIL                                               # noqa: E402
import torch                                             # noqa: E402
import torchvision                                       # noqa: E402
from PIL import Image, ImageOps                          # noqa: E402
from torchvision import transforms as T                  # noqa: E402

from classifier import model as cmodel                   # noqa: E402
from classifier import provenance as prov                # noqa: E402
from classifier.config import PREPROCESS_SCHEMA, ConfigError, preprocess_problems, read_config   # noqa: E402
from classifier.gsd import GSDSource                     # noqa: E402
from foundation import common as cm                      # noqa: E402
from foundation import run_manifest as rm                # noqa: E402

LOG_COLUMNS = ["epoch", "train_loss", "train_accuracy", "selection_accuracy"]
INTERPOLATION = {"nearest": T.InterpolationMode.NEAREST, "bilinear": T.InterpolationMode.BILINEAR,
                 "bicubic": T.InterpolationMode.BICUBIC}


class _ExifTranspose:                                   # module-level classes, so DataLoader workers can pickle them
    def __call__(self, im):
        return ImageOps.exif_transpose(im)


class _ToRGB:
    def __call__(self, im):
        return im.convert("RGB")


def make_transform(pre, train):
    """The exact image transform a preprocess block describes (steps and order: classifier.config.preprocess_problems).

    Every value comes from the block (PV-8); no library default decides the model input. Raises ValueError for an
    incomplete or malformed block. `train=False` (selection and inference) leaves out train_augment."""
    problems = preprocess_problems(pre)
    if problems:
        raise ValueError("invalid preprocess block: " + "; ".join(problems))
    steps = [_ExifTranspose()] if pre["exif_transpose"] else []
    steps += [_ToRGB(), T.Resize(pre["resize"]["shorter_side"], INTERPOLATION[pre["resize"]["interpolation"]]),
              T.CenterCrop(pre["crop"]["center"])]
    if train:
        for aug in pre["train_augment"]:                # only hflip exists (classifier.config.AUGMENT)
            steps.append(T.RandomHorizontalFlip(p=aug["p"]))
    steps.append(T.ToTensor())
    if pre["normalize"] is not None:
        steps.append(T.Normalize(pre["normalize"]["mean"], pre["normalize"]["std"]))
    return T.Compose(steps)


def inference_transform(meta):
    """The selection/inference transform recorded in a checkpoint's metadata (refuses another schema version)."""
    if meta.get("preprocess_schema") != PREPROCESS_SCHEMA:
        raise ValueError(f"checkpoint preprocess_schema {meta.get('preprocess_schema')!r} is not {PREPROCESS_SCHEMA}")
    return make_transform(meta["preprocess"], train=False)


class GSDImageDataset(torch.utils.data.Dataset):
    """Images read in place from the dataset; each process opens its own read-only source (Windows-safe)."""

    def __init__(self, gsd_path, images, class_names, transform):
        self.gsd_path, self.images, self.transform = Path(gsd_path), list(images), transform
        self.index = {n: i for i, n in enumerate(class_names)}
        self._src = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_src"] = None
        return state

    def __len__(self):
        return len(self.images)

    def close(self):
        if self._src is not None:
            self._src.close()
            self._src = None

    def __getitem__(self, i):
        if self._src is None:
            self._src = GSDSource(self.gsd_path)
        img = self.images[i]
        with Image.open(io.BytesIO(self._src.read_bytes(img.image_id))) as im:
            x = self.transform(im)                      # EXIF and RGB handling are steps of the transform
        return x, self.index[img.class_name]


def _write_new(path, data):
    with open(path, "xb") as fh:
        fh.write(data)


def _save_global_state():
    """Everything _seed_everything changes, so _restore can put the caller's global state back."""
    return {"random": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "det": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "benchmark": torch.backends.cudnn.benchmark, "cudnn_det": torch.backends.cudnn.deterministic,
            "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def _seed_everything(seed, deterministic, device, saved):
    """Seed and configure determinism (`saved` from _save_global_state, taken before any change)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic and device == "cuda" and saved["cublas"] is None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic


def _restore(saved):
    random.setstate(saved["random"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"])
    if saved["cuda"] is not None:
        torch.cuda.set_rng_state_all(saved["cuda"])
    torch.use_deterministic_algorithms(saved["det"], warn_only=saved["warn_only"])
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved["benchmark"], saved["cudnn_det"]
    if saved["cublas"] is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = saved["cublas"]


def _add_input_checked(run, rel, expected_sha256, what):
    """Record an input and refuse if its bytes differ from the bytes the run actually used."""
    run.add_input(rel)
    if run.inputs[-1]["sha256"] != expected_sha256:
        raise RuntimeError(f"{what} {rel} changed after it was read for this run")


def _accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += int((pred == y).sum())
            total += len(y)
    return correct / total


def _optimizer(cfg, params):
    o = cfg["optimizer"]
    if o["name"] == "sgd":
        return torch.optim.SGD(params, lr=o["lr"], momentum=o["momentum"], weight_decay=o["weight_decay"])
    return torch.optim.Adam(params, lr=o["lr"], weight_decay=o["weight_decay"])


def run_training(config_path, *, data_root, repo_root=cm.REPO_ROOT, git_info=rm.git_info, now=rm._utc_now,
                 rand=None):
    """Run one classifier training run and return its run folder. Raises before any folder exists if the
    config, the data or the device is not usable; afterwards a failure is recorded as a failed run."""
    cfg, cfg_sha256 = read_config(repo_root, config_path)
    clash = prov.preprocess_id_conflicts(data_root, cfg["preprocess"])
    if clash:
        raise ConfigError(f"preprocess.preprocess_id '{cfg['preprocess']['preprocess_id']}' is already used by classifier "
                          f"run(s) {', '.join(clash)} with a different preprocess block; a changed block needs a new ID")
    plan = prov.plan_training(cfg, data_root, repo_root)
    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config asks for device cuda, but PyTorch reports no usable CUDA device")
    rand = rand or (lambda: int.from_bytes(os.urandom(2), "big"))
    run_id = rm.new_run_id("classifier", now, rand)
    names = plan.category.names
    weights_cfg = cfg["model"]["initial_weights"]
    initial = weights_sha256 = None
    if weights_cfg["source"] == "file":                 # read once: load and hash the same bytes
        weights_bytes = cm.resolve_inside(data_root, weights_cfg["path"]).read_bytes()
        weights_sha256 = hashlib.sha256(weights_bytes).hexdigest()
        try:                                            # checked here, so an unusable file never creates a run folder
            initial = torch.load(io.BytesIO(weights_bytes), map_location="cpu", weights_only=True)
            cmodel.build_model(len(names), cfg["model"]["fine_tune"], initial)    # strict load: keys and shapes
        except Exception as ex:                         # noqa: BLE001 - torch raises many types for a bad file
            first = str(ex).strip().splitlines()[0] if str(ex).strip() else type(ex).__name__
            raise ConfigError(f"model.initial_weights.path {weights_cfg['path']} is not a usable ResNet-18 "
                              f"(ImageNet-shaped) state dict: {first}") from None
        del weights_bytes
    saved = _save_global_state()
    try:                                                # restore even if seeding itself fails part way
        _seed_everything(cfg["seed"], cfg["deterministic"], device, saved)
        with rm.Run.start("classifier", config_path, data_root=data_root, repo_root=repo_root,
                          seeds={"python": cfg["seed"], "numpy": cfg["seed"], "torch": cfg["seed"]}, device=device,
                          git_info=git_info, now=now, rand=rand, run_id=run_id, category_list_id=plan.category.list_id,
                          training_set=prov.training_set_record(plan, run_id)) as run:
            if run.base["config_sha256"] != cfg_sha256 or run.base["config"] != cfg:
                raise RuntimeError(f"{config_path} changed after it was validated for this run")
            _write_new(run.dir / prov.TRAINING_LIST, prov.image_list_bytes(plan.training_images))
            run.add_output(prov.TRAINING_LIST)
            if plan.selection_images:
                _write_new(run.dir / prov.SELECTION_LIST, prov.image_list_bytes(plan.selection_images))
                run.add_output(prov.SELECTION_LIST)
            _add_input_checked(run, cfg["dataset"]["gsd_path"], plan.gsd_sha256, "dataset")
            if weights_sha256 is not None:
                _add_input_checked(run, weights_cfg["path"], weights_sha256, "initial weights file")
            if cfg["training"].get("fold") is not None:
                _add_input_checked(run, cfg["training"]["fold"]["fold_file"], plan.fold_file_sha256, "fold file")
            result = _train(run, cfg, plan, names, initial, device)
            if cm.sha256_file(plan.gsd_path) != plan.gsd_sha256:    # images are read lazily during training
                raise RuntimeError(f"dataset {cfg['dataset']['gsd_path']} changed while the run was training")
            _write_outputs(run, cfg, plan, names, *result)  # only after every check: a failed run has no checkpoint
    finally:
        _restore(saved)
    return run.dir


def _train(run, cfg, plan, names, initial, device):
    pre = cfg["preprocess"]
    datasets = [GSDImageDataset(plan.gsd_path, plan.training_images, names, make_transform(pre, train=True))]
    if plan.selection_images:
        datasets.append(GSDImageDataset(plan.gsd_path, plan.selection_images, names, make_transform(pre, train=False)))
    try:
        return _fit(cfg, names, initial, device, datasets)
    finally:                                            # release the dataset ZIP (Windows keeps open files locked)
        for d in datasets:
            d.close()


def _fit(cfg, names, initial, device, datasets):
    """Train; return (model, log rows, selected epoch, epochs run). Writes nothing."""
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader = torch.utils.data.DataLoader(datasets[0], batch_size=cfg["batch_size"], shuffle=True,
                                               generator=gen, num_workers=cfg["num_workers"])
    sel_loader = None
    if len(datasets) > 1:
        sel_loader = torch.utils.data.DataLoader(datasets[1], batch_size=cfg["batch_size"], shuffle=False,
                                                 num_workers=cfg["num_workers"])
    model = cmodel.build_model(len(names), cfg["model"]["fine_tune"], initial).to(device)
    opt = _optimizer(cfg, [p for p in model.parameters() if p.requires_grad])
    sel = cfg.get("selection") or {}
    keep_best = sel.get("checkpoint_rule") == "best_selection_accuracy"
    patience = sel.get("early_stopping_patience")
    best_acc, best_state, best_epoch, stale, log = -1.0, None, 0, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        cmodel.set_train_mode(model, cfg["model"]["fine_tune"])   # frozen layers stay in eval mode (PV-9)
        loss_sum = correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss ({loss.item()}) in epoch {epoch}: training diverged, "
                                   f"so the run is marked failed and no checkpoint is written")
            loss.backward()
            opt.step()
            loss_sum += loss.detach().item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
        sel_acc = _accuracy(model, sel_loader, device) if sel_loader is not None else None
        log.append({"epoch": epoch, "train_loss": repr(loss_sum / total), "train_accuracy": repr(correct / total),
                    "selection_accuracy": "" if sel_acc is None else repr(sel_acc)})
        if sel_acc is not None and sel_acc > best_acc:   # first epoch with the highest accuracy wins ties
            best_acc, best_epoch, stale = sel_acc, epoch, 0
            if keep_best:
                best_state = copy.deepcopy(model.state_dict())
        elif sel_acc is not None:
            stale += 1
        if patience is not None and stale >= patience:
            break
    selected = epoch
    if keep_best:
        model.load_state_dict(best_state)
        selected = best_epoch
    return model, log, selected, epoch


def _write_outputs(run, cfg, plan, names, model, log, selected, epoch):
    """Write training_log.csv and checkpoint.pt (exclusively) and record them as run outputs, all or nothing:
    if any step fails, the files created here and their output records are removed and the error is re-raised."""
    created, recorded = [], len(run.outputs)
    try:
        _write_log_and_checkpoint(run, cfg, plan, names, model, log, selected, epoch, created)
    except BaseException as exc:
        del run.outputs[recorded:]
        for p in created:
            try:
                p.unlink(missing_ok=True)
            except OSError as un:                       # e.g. locked on Windows; keep the original error
                exc.add_note(f"could not remove {p.name} after the failure: {un}")
        raise


def _write_log_and_checkpoint(run, cfg, plan, names, model, log, selected, epoch, created):
    pre = cfg["preprocess"]
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, LOG_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(log)
    with open(run.dir / "training_log.csv", "xb") as fh:
        created.append(run.dir / "training_log.csv")
        fh.write(buf.getvalue().encode("utf-8"))
    run.add_output("training_log.csv")
    meta = {"classifier_run_id": run.run_id, "architecture": "resnet18", "fine_tune": cfg["model"]["fine_tune"],
            "category_list_id": plan.category.list_id, "category_list_sha256": plan.category.sha256,
            "category_names": list(names), "preprocess": copy.deepcopy(pre), "preprocess_schema": PREPROCESS_SCHEMA,
            "selected_epoch": selected, "epochs_run": epoch,
            "training_image_count": len(plan.training_images), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "pillow": str(PIL.__version__)}
    with open(run.dir / prov.CHECKPOINT, "xb") as fh:  # exclusive: an existing file is never replaced or removed
        created.append(run.dir / prov.CHECKPOINT)
        cmodel.write_checkpoint(fh, model.cpu(), meta)
    run.add_output(prov.CHECKPOINT)


def main(argv=None):
    ap = argparse.ArgumentParser(description="A2: train the ResNet-18 classifier (one clf run).")
    ap.add_argument("--config", required=True, help="configs/classifier/<name>.json (relative to the repository)")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"), help="default: $VG_DATA_ROOT")
    a = ap.parse_args(argv)
    if not a.data_root:
        print("ERROR: set VG_DATA_ROOT or pass --data-root", file=sys.stderr)
        return 1
    try:
        run_dir = run_training(a.config, data_root=a.data_root)
    except (ConfigError, prov.ProvenanceError) as ex:   # refused before any run folder was created
        print(f"ERROR: {ex}", file=sys.stderr)
        return 1
    except (RuntimeError, OSError, ValueError) as ex:   # a started run is recorded as failed in its manifest
        print(f"ERROR: {type(ex).__name__}: {ex}", file=sys.stderr)
        for note in getattr(ex, "__notes__", []):      # e.g. a finalization failure attached by the run helper
            print(f"NOTE: {note}", file=sys.stderr)
        return 1
    print(f"classifier run written: {Path(run_dir).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
