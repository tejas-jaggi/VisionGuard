"""A3: inference runs (an `inf` run): one verified classifier checkpoint -> contract 1. Needs PyTorch and torchvision.

    python src/classifier/infer.py --config configs/inference/<name>.json      (VG_DATA_ROOT must be set)

The config (classifier.config.validate_inference_config) names the classifier run and the input: GSD splits, or a
contract-3 team_images.csv. Before any run folder exists, a run:
1. loads the classifier run through classifier.provenance.load_classifier_run (status ok, every recorded output
   re-hashed, the category file unchanged; recorded inputs are not re-hashed there, the dataset is checked in
   step 4 for GSD input), reads the checkpoint bytes once, checks them against the recorded sha256 and loads
   them (weights_only);
2. checks the checkpoint metadata against the run (run ID, architecture, category list ID, hash and row order,
   the preprocess block recorded in the run's config) and rebuilds the transform from the checkpoint metadata
   (classifier.train.inference_transform; an unknown preprocess schema is refused). The inference config has no
   preprocessing setting, so nothing else can change the model input;
3. refuses a preprocess_id that another ok classifier run uses for a different preprocess block;
4. GSD input: the dataset file the classifier run recorded, with the same sha256; every image of the listed splits
   in index order. Team input: team_images.csv must be recorded, with its current sha256, by an ok
   collection_export run, and pass the contract-3 validator (validators/validate_c3.py, unchanged): pilot photos,
   duplicate IDs, wrong hashes, undecodable or GPS-tagged photos are all refused there.
Then it starts a write-once run folder VG_DATA_ROOT/outputs/inference/<run_id>/ (run-manifest helper, stage
inference), records as inputs the checkpoint (the only input under outputs/classifier/<clf>/ whose sha256 is the
checkpoint's, as contract 1 requires), the classifier's image lists and every data file it reads, each compared
with the bytes already used, predicts in eval mode, checks the dataset ZIP is unchanged (each team
photo is checked against its sha256 as it is read), and writes predictions.csv + arrays.npz last through
classifier.contract1 (in_classifier_training = membership of the recorded training set only; selection images
stay false). Label-kind review gate (FZ-12): when team rows change label_kind under the classifier's list, the run
writes label_kind_changes.csv, records it, and fails with no contract-1 file. Rerunning with approval records is
not implemented (an inference config naming label_kind_approvals is refused).
Not tested: CUDA inference (the code allows device cuda; only CPU has run), real data of any kind."""
import argparse
import csv
import hashlib
import importlib.util
import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):                           # run as a script: make src/ importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                       # noqa: E402
import torch                                             # noqa: E402
from PIL import Image                                    # noqa: E402

from classifier import contract1 as c1                   # noqa: E402
from classifier import model as cmodel                   # noqa: E402
from classifier import provenance as prov                # noqa: E402
from classifier import train                             # noqa: E402
from classifier.config import TEAM_IMAGES_RE, ConfigError, preprocess_problems, read_inference_config   # noqa: E402
from classifier.gsd import GSDError, GSDSource, load_classes, load_split   # noqa: E402
from foundation import common as cm                      # noqa: E402
from foundation import run_manifest as rm                # noqa: E402

MAX_LISTED = 20


@dataclass(frozen=True)
class InferenceResult:
    run_dir: Path
    rows: int
    # Predicted images that were in the classifier's selection set: not training images (in_classifier_training
    # is false), but they influenced the checkpoint. See classifier.provenance.ClassifierRun.selection_image_ids.
    selection_rows: int


class _GSDImages(torch.utils.data.Dataset):
    """Images read in place from the dataset; each process opens its own read-only source (Windows-safe)."""

    def __init__(self, gsd_path, image_ids, transform):
        self.gsd_path, self.image_ids, self.transform, self._src = Path(gsd_path), list(image_ids), transform, None

    def __getstate__(self):
        return dict(self.__dict__, _src=None)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, i):
        if self._src is None:
            self._src = GSDSource(self.gsd_path)
        with Image.open(io.BytesIO(self._src.read_bytes(self.image_ids[i]))) as im:
            return self.transform(im)

    def close(self):
        if self._src is not None:
            self._src.close()
            self._src = None


class _TeamPhotos(torch.utils.data.Dataset):
    """Team photos under VG_DATA_ROOT; each one is checked against its contract-3 sha256 as it is read."""

    def __init__(self, data_root, photos, transform):
        self.data_root, self.photos, self.transform = Path(data_root), list(photos), transform

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, i):
        rel, sha256 = self.photos[i]
        data = cm.resolve_inside(self.data_root, rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"{rel} changed after team_images.csv was checked (sha256 differs)")
        with Image.open(io.BytesIO(data)) as im:
            return self.transform(im)

    def close(self):
        pass


def _first_line(ex):
    text = str(ex).strip()
    return text.splitlines()[0] if text else type(ex).__name__


def _load_checkpoint(data_root, clf):
    """(model, meta, transform) from the verified checkpoint, read once; refuses metadata that does not match."""
    try:
        data = cm.resolve_inside(data_root, clf.checkpoint_path).read_bytes()
    except (OSError, ValueError) as ex:
        raise prov.ProvenanceError(f"cannot read {clf.checkpoint_path}: {ex}") from None
    if hashlib.sha256(data).hexdigest() != clf.checkpoint_sha256:
        raise prov.ProvenanceError(f"{clf.checkpoint_path} changed after it was verified (sha256 differs)")
    try:
        model, meta = cmodel.load_checkpoint(io.BytesIO(data))
    except Exception as ex:                             # noqa: BLE001 - torch raises many types for a bad file
        raise prov.ProvenanceError(f"cannot load {clf.checkpoint_path}: {_first_line(ex)}") from None
    want = {"classifier_run_id": clf.run_id, "architecture": "resnet18", "category_list_id": clf.category_list_id,
            "category_list_sha256": clf.category_list_sha256, "category_names": list(clf.category_names),
            "fine_tune": clf.config_fine_tune}                  # must agree with the run's recorded model config
    problems = [f"checkpoint metadata {k} is {meta.get(k)!r}, but the classifier run has {v!r}"
                for k, v in want.items() if meta.get(k) != v]
    pre_problems = preprocess_problems(meta.get("preprocess"))
    if pre_problems:
        problems.append("checkpoint preprocess block is invalid: " + "; ".join(pre_problems))
    elif meta["preprocess"] != clf.config_preprocess:
        problems.append("checkpoint preprocess block (in its metadata) differs from the preprocess block recorded in "
                        "the classifier run's manifest config")
    if problems:
        raise prov.ProvenanceError(f"checkpoint of {clf.run_id} does not match its run: " + "; ".join(problems))
    try:
        transform = train.inference_transform(meta)
    except ValueError as ex:
        raise prov.ProvenanceError(str(ex)) from None
    return model, meta, transform


def _gsd_inputs(data_root, clf, splits):
    """(dataset path, sha256, records) for every image of the splits, from the classifier's own dataset file."""
    if not clf.gsd_path:
        raise prov.ProvenanceError(f"classifier run {clf.run_id} does not record exactly one dataset input")
    try:
        path = cm.resolve_inside(data_root, clf.gsd_path)
        sha256 = cm.sha256_file(path)
        if sha256 != clf.gsd_sha256:
            raise prov.ProvenanceError(f"dataset {clf.gsd_path} is not the file classifier run {clf.run_id} recorded "
                                       f"(sha256 differs)")
        with GSDSource(path) as src:
            classes = load_classes(src)
            images = [img for s in splits for img in load_split(src, s, classes)]
    except (GSDError, OSError, ValueError) as ex:
        raise prov.ProvenanceError(str(ex)) from None
    return path, sha256, [c1.ImageRecord.from_gsd(img) for img in images]


def _validate_c3(csv_path, data_root, config_root):
    """The unchanged contract-3 validator, loaded from the repository without writing bytecode there."""
    spec = importlib.util.spec_from_file_location("vg_validate_c3", cm.REPO_ROOT / "validators" / "validate_c3.py")
    module = importlib.util.module_from_spec(spec)
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module.validate(csv_path, data_root, config_root)


def _team_inputs(data_root, rel, config_root):
    """(col_run_id, csv sha256, records, [(photo path, sha256)]) from a verified contract-3 export."""
    col_id = TEAM_IMAGES_RE.fullmatch(rel).group(1)
    folder = f"outputs/collection_export/{col_id}"
    try:
        m = cm.load_json(cm.resolve_inside(data_root, f"{folder}/run_manifest.json"))
        data = cm.resolve_inside(data_root, rel).read_bytes()
    except (OSError, ValueError) as ex:
        raise prov.ProvenanceError(f"cannot read the collection export {col_id}: {ex}") from None
    if not isinstance(m, dict) or m.get("stage") != "collection_export" or m.get("run_id") != col_id \
            or m.get("status") != "ok":
        raise prov.ProvenanceError(f"{folder}/run_manifest.json is not the manifest of an ok collection_export run {col_id}")
    sha256 = hashlib.sha256(data).hexdigest()
    outputs = m.get("outputs") if isinstance(m.get("outputs"), list) else []
    if not any(isinstance(e, dict) and e.get("path") == rel and e.get("sha256") == sha256 for e in outputs):
        raise prov.ProvenanceError(f"{rel} is not recorded as an output of collection run {col_id} with its current sha256")
    report = _validate_c3(cm.resolve_inside(data_root, rel), data_root, config_root)
    if report.errors:
        listed = [f"[{c}] {msg}" for c, msg in report.errors[:MAX_LISTED]]
        raise prov.ProvenanceError(f"{rel} fails the contract-3 validator ({len(report.errors)} error(s)): " + "; ".join(listed))
    if cm.sha256_file(cm.resolve_inside(data_root, rel)) != sha256:
        raise prov.ProvenanceError(f"{rel} changed while it was being validated")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    return col_id, sha256, [c1.ImageRecord.from_team_row(r) for r in rows], [(r["relative_path"], r["sha256"]) for r in rows]


def _predict(model, dataset, cfg, device):
    """(logits, features) as float32 arrays, in dataset order. Eval mode, no gradients."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False,
                                         num_workers=cfg["num_workers"])
    model = model.to(device).eval()
    logits, features = [], []
    with torch.inference_mode():
        for x in loader:
            lg, ft = cmodel.logits_and_features(model, x.to(device))
            logits.append(lg.float().cpu().numpy())
            features.append(ft.float().cpu().numpy())
    return np.concatenate(logits).astype(np.float32), np.concatenate(features).astype(np.float32)


def run_inference(config_path, *, data_root, repo_root=cm.REPO_ROOT, git_info=rm.git_info, now=rm._utc_now, rand=None):
    """Run one inference run and return an InferenceResult. Raises before any folder exists if the config, the
    classifier run, its checkpoint or the input is not usable; afterwards a failure is recorded as a failed run."""
    icfg, cfg_sha256 = read_inference_config(repo_root, config_path)
    device = icfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config asks for device cuda, but PyTorch reports no usable CUDA device")
    clf = prov.load_classifier_run(data_root, icfg["classifier_run_id"], repo_root)
    model, meta, transform = _load_checkpoint(data_root, clf)
    clash = [r for r in prov.preprocess_id_conflicts(data_root, meta["preprocess"]) if r != clf.run_id]
    if clash:
        raise prov.ProvenanceError(f"preprocess_id '{meta['preprocess']['preprocess_id']}' also names a different "
                                   f"preprocess block in classifier run(s) {', '.join(clash)}")
    source, upstream = icfg["input"]["source"], [clf.run_id]
    if source == "gsd":
        gsd_path, gsd_sha256, records = _gsd_inputs(data_root, clf, icfg["input"]["splits"])
        dataset = _GSDImages(gsd_path, [r.image_id for r in records], transform)
    else:
        col_id, csv_sha256, records, photos = _team_inputs(data_root, icfg["input"]["team_images"], repo_root)
        upstream.append(col_id)
        dataset = _TeamPhotos(data_root, photos, transform)
    rand = rand or (lambda: int.from_bytes(os.urandom(2), "big"))
    with rm.Run.start("inference", config_path, data_root=data_root, repo_root=repo_root, seeds={}, device=device,
                      git_info=git_info, now=now, rand=rand, category_list_id=clf.category_list_id,
                      classifier_run_id=clf.run_id, upstream_run_ids=upstream) as run:
        if run.base["config_sha256"] != cfg_sha256 or run.base["config"] != icfg:
            raise RuntimeError(f"{config_path} changed after it was validated for this run")
        train._add_input_checked(run, clf.checkpoint_path, clf.checkpoint_sha256, "checkpoint")
        train._add_input_checked(run, clf.training_list_path, clf.training_list_sha256, "training image list")
        if clf.selection_list_path:
            train._add_input_checked(run, clf.selection_list_path, clf.selection_list_sha256, "selection image list")
        if source == "gsd":
            train._add_input_checked(run, clf.gsd_path, gsd_sha256, "dataset")
        else:
            train._add_input_checked(run, icfg["input"]["team_images"], csv_sha256, "team_images.csv")
            for rel, sha256 in photos:
                train._add_input_checked(run, rel, sha256, "team photo")
        try:
            logits, features = _predict(model, dataset, icfg, device)
        finally:                                        # release the dataset ZIP (Windows keeps open files locked)
            dataset.close()
        if source == "gsd" and cm.sha256_file(gsd_path) != gsd_sha256:
            raise RuntimeError(f"dataset {clf.gsd_path} changed while the run was predicting")
        try:
            preds = c1.build_predictions(records, logits, features, category_list_id=clf.category_list_id,
                                         category_list_sha256=clf.category_list_sha256, config_root=repo_root,
                                         inference_run_id=run.run_id, classifier_run_id=clf.run_id,
                                         checkpoint_sha256=clf.checkpoint_sha256,
                                         preprocess_id=meta["preprocess"]["preprocess_id"],
                                         training_image_ids=clf.training_image_ids)
        except c1.ProvenanceReviewRequired as ex:      # FZ-12: keep the review evidence; no contract-1 file
            c1.write_label_kind_changes(run.dir, ex.changes)
            run.add_output("label_kind_changes.csv")
            ex.run_dir = Path(run.dir)                  # lets the caller say truthfully where the evidence is
            raise
        c1.write_predictions(run, preds)                # last step: nothing can fail after the files exist
    selection = set(clf.selection_image_ids)
    return InferenceResult(run.dir, len(records), sum(r.image_id in selection for r in records))


def _print_notes(ex):
    """Print the notes attached to an exception (for example a run-manifest finalization failure) to stderr."""
    for note in getattr(ex, "__notes__", []):
        print(f"NOTE: {note}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description="A3: run one classifier checkpoint on GSD or team images (one inf run).")
    ap.add_argument("--config", required=True, help="configs/inference/<name>.json (relative to the repository)")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"), help="default: $VG_DATA_ROOT")
    ap.add_argument("--repo-root", default=str(cm.REPO_ROOT), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not a.data_root:
        print("ERROR: set VG_DATA_ROOT or pass --data-root", file=sys.stderr)
        return 1
    try:
        result = run_inference(a.config, data_root=a.data_root, repo_root=a.repo_root)
    except c1.ProvenanceReviewRequired as ex:
        # FZ-12 policy A (approved): say where the evidence is only if it exists; never print the rows themselves.
        run_dir = getattr(ex, "run_dir", None)
        notes = getattr(ex, "__notes__", [])
        n = len(ex.changes)
        rows, them = (f"{n} changed row", "it") if n == 1 else (f"{n} changed rows", "them")
        if run_dir is not None and (run_dir / "label_kind_changes.csv").is_file():
            where = f"label_kind_changes.csv ({rows}) is in the failed run folder {run_dir.name}"
        else:                                           # state only what is observed; the NOTE (if any) says why
            folder = f" {run_dir.name}" if run_dir is not None else ""
            where = (f"label_kind_changes.csv is NOT in the failed run folder{folder}"
                     f"{' (see NOTE below for why)' if notes else ''}. This command cannot show the {rows}; Python "
                     f"code that calls classifier.infer.run_inference() receives {them} as "
                     f"ProvenanceReviewRequired.changes. To write the file again, fix the problem and rerun this command")
        print(f"ERROR: label_kind review gate (FZ-12): {ex.message}. {where}; no contract-1 file was written",
              file=sys.stderr)
        _print_notes(ex)
        return 1
    except (ConfigError, prov.ProvenanceError) as ex:   # refused before any run folder was created
        print(f"ERROR: {ex}", file=sys.stderr)
        return 1
    except (RuntimeError, OSError, ValueError) as ex:   # a started run is recorded as failed in its manifest
        print(f"ERROR: {type(ex).__name__}: {ex}", file=sys.stderr)
        _print_notes(ex)                                # e.g. a finalization failure attached by the run helper
        return 1
    print(f"inference run written: {result.run_dir.name} ({result.rows} rows; {result.selection_rows} of them are "
          f"images the classifier used for model selection)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
