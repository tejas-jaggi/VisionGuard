"""Synthetic contract-1 material for the reliability and evaluation tests.

Everything is generated into a temporary folder (a Workspace):
  * config_root/configs/...  a fixture-only config root: the interface-gate fixtures' category lists and
                             allowed values (fixtures/make_fixtures.py), a small list SYN6-a, and run configs;
  * data_root/outputs/...    a classifier run manifest recording the classifier's training set, and inference
                             runs (predictions.csv, arrays.npz, run_manifest.json) that pass the contract-1
                             validator.
Unfamiliar team items alternate between two fictional codes, one mapped to each unfamiliar group in the
workspace's configs/collection/allowed_values.json (the only unfamiliar map; see set_unfamiliar_strata). write_reliability_run writes a contract-2 run with controlled scores, so evaluation can be
tested without training any predictor.
A planted signal controls how well correct and wrong predictions separate in the model inputs, so the trained
methods can be checked against chance: each photo gets a hidden difficulty z; harder photos are more often
predicted wrongly, have a smaller top-1 logit margin, and carry z (plus noise) in their first feature; and
wrong predictions favour one class, so the class-ordered softmax vector alone also carries signal. With
signal=0 neither the predicted class, the margin nor the features say anything about correctness.
No real photos, dataset images or personal data; every ID is fictional."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "fixtures"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from foundation import common as cm                     # noqa: E402
import make_fixtures as mf                              # noqa: E402  (interface-gate fixture generator)

C1_COLS = cm.contract_columns("c1_predictions", "predictions.csv")
LIST_ID = "SYN6-a"
CLASSES = [("Banana", "BANA", 6), ("Granny-Smith", "GRSM", 1), ("Yellow-Onion", "YONI", 68),
           ("Lemon", "LEMO", 8), ("Lime", "LIME", 9), ("Avocado", "AVOC", 4)]      # (name, item code, class id)
NAMES = [name for name, _, _ in CLASSES]
SINK_CLASS = "Lemon"                                  # receives a growing share of wrong predictions
OUT_OF_LIST = ["Kiwi", "Mango"]                       # class names outside SYN6-a
UNF_CODE = "ZZAA"                                     # the fixtures' fictional unfamiliar code (grocery group)
UNF_CODE_OOD = "ZZAB"                                 # a second fictional code (out-of-domain group)
UNF_CODES = (UNF_CODE, UNF_CODE_OOD)
CONFIG_IDS = {"baseline-top1-v1": "baseline", "lr-scores-features-v1": "lr", "mlp-scores-features-v1": "mlp",
              "lr-scores-only-v1": "lr"}
SIGNAL_STRENGTH = {"lr-scores-features-v1": 2.0, "mlp-scores-features-v1": 1.6, "lr-scores-only-v1": 0.8}
CONDITION_PAIRS = [("PLN", "CLT"), ("HND", "BAG"), ("PLN", "BAG"), ("CLT", "HND")]
CLF = "clf-20261202-080000-5c01"
TRAIN_INF = "inf-20261202-090000-0a01"
SCORED_INF = "inf-20261202-091500-0b02"
CHECKPOINT = b"synthetic checkpoint bytes"
RUN_KW = {"git_info": lambda repo_root: ("synthetic-test", True)}     # Run.start injection for tests


# --- no Git in tests ---------------------------------------------------------------------------------------------
# foundation.run_manifest.git_info runs `git rev-parse` / `git status` whenever a caller does not inject a stub.
# Tests must never start Git: NoGitPopen refuses to start any Git process (no process is created) and raises
# GitInvoked, which Run.start does not catch, so the test fails loudly instead of quietly calling Git.
# setUpModule in the stage test modules installs it for every in-process call; CHILD_NO_GIT does the same at the
# top of a `python -c` child, and child_main runs a stage's main() there with RUN_KW's stub injected.
class GitInvoked(AssertionError):
    """A test tried to start a Git process (usually run_manifest.git_info without an injected stub)."""


def _is_git(args):
    first = args.split()[0] if isinstance(args, str) and args.split() else (args[0] if args else "")
    return Path(os.fsdecode(first)).name.lower() in ("git", "git.exe")


class NoGitPopen(subprocess.Popen):
    """subprocess.Popen that refuses Git commands before any process starts."""

    def __init__(self, args, *a, **kw):
        if _is_git(args):
            raise GitInvoked(f"test tried to run Git: {args!r}")
        super().__init__(args, *a, **kw)


def git_blocked():
    """A patcher (start/stop, or a context manager) that installs NoGitPopen."""
    return mock.patch.object(subprocess, "Popen", NoGitPopen)


CHILD_NO_GIT = (
    "import os, subprocess\n"
    "_Popen = subprocess.Popen\n"
    "class _NoGitPopen(_Popen):\n"
    "    def __init__(self, args, *a, **kw):\n"
    "        first = args.split()[0] if isinstance(args, str) and args.split() else (args[0] if args else '')\n"
    "        if os.path.basename(os.fsdecode(first)).lower() in ('git', 'git.exe'):\n"
    "            raise AssertionError('GitInvoked: test tried to run Git: %r' % (args,))\n"
    "        _Popen.__init__(self, args, *a, **kw)\n"
    "subprocess.Popen = _NoGitPopen\n")


def child_main(module, run_function, argv, prelude=""):
    """`python -c` code: block Git, run `prelude`, then module.main(argv) with RUN_KW's git_info stub injected into
    module.<run_function> (the function main() calls), so the child never reaches the default git_info."""
    return (CHILD_NO_GIT + "import functools, sys\n" + f"sys.path.insert(0, {str(REPO / 'src')!r})\n" + prelude
            + f"import {module} as m\n"
            + f"m.{run_function} = functools.partial(m.{run_function}, git_info=lambda root: ('synthetic-test', True))\n"
            + f"sys.exit(m.main({list(map(str, argv))!r}))\n")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _write_files(root, files):
    for rel, content in files.items():
        p = Path(root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)


class Workspace:
    """A temporary data root and a fixture-only config root for one test."""

    def __init__(self, tmp_dir):
        self.root = Path(tmp_dir)
        self.data_root = self.root / "data_root"
        self.config_root = self.root / "config_root"
        self.data_root.mkdir(parents=True, exist_ok=True)
        _write_files(self.root, mf.config_files())
        # A-28: the approved reliability allowed values (pending_ta_sources empty), not the gate fixture's file,
        # whose pending source exists only to test the contract-2 validator's warning.
        rel_allowed = "configs/reliability/allowed_values.json"
        (self.config_root / rel_allowed).write_bytes((REPO / rel_allowed).read_bytes())
        set_unfamiliar_strata(self, [UNF_CODE], [UNF_CODE_OOD])
        cm.write_csv(self.config_root / "configs" / "categories" / f"{LIST_ID}.csv", ["class_name", "gsd_class_id"],
                     [{"class_name": n, "gsd_class_id": str(i)} for n, _, i in CLASSES])

    def run_dir(self, stage, run_id):
        return self.data_root / "outputs" / stage / run_id

    def write_config(self, cfg, name="synthetic-v1.json", stage="reliability"):
        """Write a run config for `stage` into the config root and return its config path."""
        rel = f"configs/{stage}/{name}"
        (self.config_root / rel).parent.mkdir(parents=True, exist_ok=True)
        cm.write_json(self.config_root / rel, cfg)
        return rel


def set_unfamiliar_strata(ws, grocery, out_of_domain, unfamiliar_codes=None):
    """Write the workspace's collection allowed values with these stratum lists (src/collection/strata.py keys);
    unfamiliar_codes defaults to the union of the two lists."""
    codes = list(dict.fromkeys(list(grocery) + list(out_of_domain))) if unfamiliar_codes is None else unfamiliar_codes
    cm.write_json(ws.config_root / "configs" / "collection" / "allowed_values.json",
                  dict(mf.COLLECTION_CFG, unfamiliar_codes=list(codes), unfamiliar_codes_grocery=list(grocery),
                       unfamiliar_codes_out_of_domain=list(out_of_domain)))


def reliability_config(**changes):
    """The repository's reliability config (its method configurations and training source), with small,
    fast settings for synthetic tests in place of the unset values. `changes` replace top-level keys."""
    cfg = json.loads((REPO / "configs" / "reliability" / "reliability-v1.json").read_text(encoding="utf-8"))
    cfg.update({"description": "synthetic test settings", "status": "test values only, never for real training",
                "cross_validation": {"n_folds": 3, "selection_metric": "roc_auc"},
                "lr": {"estimator": {"max_iter": 1000}, "search_grid": {"C": [0.1, 1.0]}},
                "mlp": {"estimator": {"max_iter": 500, "learning_rate_init": 0.01, "early_stopping": True,
                                      "validation_fraction": 0.2, "n_iter_no_change": 20},
                        "search_grid": {"hidden_layer_sizes": [[16]], "alpha": [0.001, 0.1]}},
                "seeds": {"folds": 0, "lr": 0, "mlp": 0}})
    cfg.update(changes)
    return cfg


def evaluation_config(**changes):
    """The repository's evaluation config with small, fast band settings for tests. `changes` replace top-level
    keys. The unfamiliar map is not part of it (see set_unfamiliar_strata)."""
    cfg = json.loads((REPO / "configs" / "evaluation" / "evaluation-v1.json").read_text(encoding="utf-8"))
    cfg.update({"description": "synthetic test settings", "status": "test values only, never for real results",
                "seeds": {"bootstrap": 0, "prevalence_bands": 0},
                "prevalence_bands": {"n_resamples": 200, "level": 0.95}})
    cfg.update(changes)
    return cfg


def write_gate_case(ws, case_id="C1-CLEAN"):
    """Write one contract-1 interface-gate case (clean, approval or G1-* fault) from fixtures/make_fixtures.py
    into `ws`; return its inference_run_id."""
    bases = {"C1-CLEAN": mf.c1_state, "C1-APPROVAL-1": mf.c1_approval1, "C1-APPROVAL-2": mf.c1_approval2}
    if case_id in bases:
        st = bases[case_id]()
    else:
        base, mutate = mf.C1_FAULTS[case_id]
        st = bases[base]()
        mutate(st)
    files, _ = mf.c1_files(st)
    _write_files(ws.root, files)
    # the gate fixture's collection config has no stratum lists: put its one code (ZZAA) in the grocery group
    set_unfamiliar_strata(ws, [UNF_CODE], [], mf.COLLECTION_CFG["unfamiliar_codes"])
    return mf.INF


def write_classifier_run(ws, run_id=CLF, training_splits=("gsd_train",), selection_splits=None,
                         training_images=None, selection_images=None, edit=None):
    """Write a finished classifier run in the real classifier schema (classifier.provenance.training_set_record,
    checked by classifier.provenance.load_classifier_run): checkpoint, the training image list (and a selection
    image list when `selection_splits` is given) as hashed outputs, and training_set with the category-list hash.

    training_images / selection_images: (image_id, split, class_name) rows; by default one fictional image per
    listed split. `edit(manifest)` may change the manifest before it is written."""
    d = ws.run_dir("classifier", run_id)
    d.mkdir(parents=True, exist_ok=True)
    folder = f"outputs/classifier/{run_id}"

    def image_list(name, rows):
        data = ("image_id,split,class_name\n" + "".join(f"{i},{s},{c}\n" for i, s, c in rows)).encode("utf-8")
        (d / name).write_bytes(data)
        return {"path": f"{folder}/{name}", "sha256": _sha(data)}

    def default_images(splits, tag):
        return [(f"{s.removeprefix('gsd_')}/Synthetic/Banana/Banana_{tag}{k:04d}.jpg", s, "Banana")
                for k, s in enumerate(splits)]

    (d / "checkpoint.pt").write_bytes(CHECKPOINT)
    training_images = default_images(training_splits, "clf") if training_images is None else training_images
    category_file = ws.config_root / "configs" / "categories" / f"{LIST_ID}.csv"
    ts = {"splits": list(training_splits), "category_list_id": LIST_ID,
          "category_list_sha256": _sha(category_file.read_bytes()),
          "image_list": image_list("training_images.csv", training_images), "image_count": len(training_images)}
    if selection_splits is not None:
        selection_images = default_images(selection_splits, "sel") if selection_images is None else selection_images
        ts["selection_set"] = {"splits": list(selection_splits), "purposes": ["checkpoint_selection"],
                               "image_list": image_list("selection_images.csv", selection_images),
                               "image_count": len(selection_images)}
    outputs = [{"path": f"{folder}/checkpoint.pt", "sha256": _sha(CHECKPOINT)}, dict(ts["image_list"])]
    if "selection_set" in ts:
        outputs.append(dict(ts["selection_set"]["image_list"]))
    m = mf.manifest_base("classifier", run_id, outputs, category_list_id=LIST_ID, training_set=ts)
    if edit:
        edit(m)
    cm.write_json(d / "run_manifest.json", m)
    return run_id


def _predict(rng, true_label, known, signal, n_features):
    """One synthetic prediction: (pred_label, logits row, features row)."""
    z = rng.normal()                                                  # hidden difficulty of the photo
    correct = known and rng.random() < 1.0 / (1.0 + np.exp(-(1.5 - 2.0 * signal * z)))
    if correct:
        pred = true_label
    else:                                         # wrong predictions favour one "sink" class as signal grows
        options = [n for n in NAMES if n != true_label]
        weights = np.array([1.0 + 4.0 * signal * (n == SINK_CLASS) for n in options])
        pred = str(rng.choice(options, p=weights / weights.sum()))
    logits = rng.normal(0.0, 1.0, len(NAMES))
    k = NAMES.index(pred)
    others = np.delete(logits, k)
    logits[k] = others.max() + max(0.2, 2.5 - 1.0 * signal * z + 0.5 * rng.normal())
    features = rng.normal(0.0, 1.0, n_features)
    features[0] = signal * z + 0.5 * rng.normal()
    return pred, logits.astype(np.float32), features.astype(np.float32)


def write_inference_run(ws, run_id, *, gsd_test=0, gsd_train=0, dev_items=0, final_items=0, unfamiliar_items=0,
                        out_of_list_share=0.15, signal=1.0, seed=0, n_features=16, classifier_run_id=CLF,
                        mutate=None):
    """Write a synthetic inference run into `ws` and return its inference_run_id.

    gsd_test/gsd_train: number of GroceryStoreDataset-style images (a share `out_of_list_share` of the
    gsd_test images are of classes outside the list). dev_items/final_items: known team items in team_dev and
    team_final; unfamiliar_items: UNF team items in team_final. Each team item has two photos, and no item is in
    both team splits. `mutate(state)` may change the rows and arrays before they are written."""
    rng = np.random.default_rng(seed)
    rows, logits, feats = [], [], []

    def add(row, label, known):
        pred, z, f = _predict(rng, label, known, signal, n_features)
        row.update(inference_run_id=run_id, classifier_run_id=classifier_run_id, true_label=label,
                   category_list_id=LIST_ID, label_kind="known" if known else "unfamiliar", pred_label=pred,
                   top1_prob=repr(cm.softmax_max(z)), fold="", preprocess_id="syn-preprocess-v1",
                   checkpoint_sha256=_sha(CHECKPOINT))
        rows.append(row)
        logits.append(z)
        feats.append(f)

    for split, n in (("gsd_test", gsd_test), ("gsd_train", gsd_train)):
        for i in range(n):
            out = split == "gsd_test" and rng.random() < out_of_list_share
            label = str(rng.choice(OUT_OF_LIST if out else NAMES))
            add(dict(source="gsd", image_id=f"{split.removeprefix('gsd_')}/Synthetic/{label}/{label}_{i:04d}.jpg",
                     split=split, physical_item_id="", category_list_id_at_collection="", label_kind_at_collection="",
                     condition="", in_classifier_training="true" if split == "gsd_train" else "false"),
                label, not out)
    counts = {}
    items = [("team_dev", True)] * dev_items + [("team_final", True)] * final_items + [("team_final", False)] * unfamiliar_items
    for j, (split, known) in enumerate(items):
        u = UNF_CODES[(j - dev_items - final_items) % len(UNF_CODES)]
        name, code, _ = CLASSES[j % len(CLASSES)] if known else (f"UNF:{u}", u, None)
        counts[code] = counts.get(code, 0) + 1
        item = f"C-{'K' if known else 'U'}-{code}-{counts[code]:02d}"
        for cond in CONDITION_PAIRS[j % len(CONDITION_PAIRS)]:
            add(dict(source="team", image_id=f"{item}_{cond}_1", split=split, physical_item_id=item,
                     category_list_id_at_collection=LIST_ID, label_kind_at_collection="known" if known else "unfamiliar",
                     condition=cond, in_classifier_training="false"), name, known)

    state = {"rows": rows, "ids": [r["image_id"] for r in rows], "logits": np.stack(logits), "features": np.stack(feats)}
    if mutate:
        mutate(state)
    d = ws.run_dir("inference", run_id)
    d.mkdir(parents=True, exist_ok=False)
    cm.write_csv(d / "predictions.csv", C1_COLS, state["rows"])
    cm.save_npz(d / "arrays.npz", image_id=np.array(state["ids"]), logits=state["logits"], features=state["features"])
    outputs = [{"path": f"outputs/inference/{run_id}/{n}", "sha256": cm.sha256_file(d / n)}
               for n in ("predictions.csv", "arrays.npz")]
    cm.write_json(d / "run_manifest.json", mf.manifest_base(
        "inference", run_id, outputs, inputs=[{"path": f"outputs/classifier/{classifier_run_id}/checkpoint.pt",
                                               "sha256": _sha(CHECKPOINT)}],
        category_list_id=LIST_ID, classifier_run_id=classifier_run_id, upstream_run_ids=[classifier_run_id]))
    return run_id


def write_standard_runs(ws, signal=1.0, seed=0, **scored_changes):
    """A classifier run, a gsd_test training run and a team scored run from that classifier; returns
    (training_inference_run_id, scored_inference_run_id)."""
    write_classifier_run(ws)
    write_inference_run(ws, TRAIN_INF, gsd_test=1000, gsd_train=20, signal=signal, seed=seed)
    kw = dict(dev_items=40, final_items=80, unfamiliar_items=6, signal=signal, seed=seed + 1)
    kw.update(scored_changes)
    write_inference_run(ws, SCORED_INF, **kw)
    return TRAIN_INF, SCORED_INF


def write_reliability_run(ws, scored_id=SCORED_INF, training_id=TRAIN_INF, configs=CONFIG_IDS, seed=0,
                          score=None, mutate=None):
    """Write a reliability run scoring every team photo of `scored_id` and return its run ID. It passes the
    contract-2 and contract-4 checks. The baseline copies top1_prob; any other configuration scores a photo
    sigmoid(strength * (+1 if correct else -1) + noise), strength from SIGNAL_STRENGTH, unless
    `score(cid, row, rng)` gives the score. `mutate(rows)` may reorder or change the rows before writing."""
    from foundation import run_manifest as rm
    rng = np.random.default_rng(seed)
    rows_c1 = [r for _, r in cm.read_csv(ws.run_dir("inference", scored_id) / "predictions.csv", C1_COLS,
                                         cm.Report(), "C1")]
    team = [r for r in rows_c1 if r["split"] in cm.TEAM_SPLITS]
    cfg_path = ws.write_config({"description": "synthetic scores for evaluation tests",
                                "methods": [{"method": m, "method_config_id": c} for c, m in configs.items()]},
                               "synthetic-scores.json")
    run = rm.Run.start("reliability", cfg_path, data_root=ws.data_root, seeds={"synthetic": seed}, device="cpu",
                       repo_root=ws.config_root, scored_inference_run_id=scored_id,
                       training_inference_run_ids=[training_id], upstream_run_ids=[scored_id, training_id], **RUN_KW)
    with run:
        rows = []
        for cid, method in configs.items():
            for r in team:
                if method == "baseline":
                    text = r["top1_prob"]
                elif score:
                    text = repr(float(score(cid, r, rng)))
                else:
                    sign = 1.0 if r["pred_label"] == r["true_label"] else -1.0
                    z = SIGNAL_STRENGTH.get(cid, 1.0) * sign + rng.normal()
                    text = repr(float(1.0 / (1.0 + np.exp(-z))))
                rows.append({"reliability_run_id": run.run_id, "inference_run_id": scored_id,
                             "classifier_run_id": r["classifier_run_id"], "image_id": r["image_id"],
                             "split": r["split"], "method": method, "method_config_id": cid,
                             "reliability_train_source": "none" if method == "baseline" else "gsd_test",
                             "score": text, "diagnostic": "false"})
        if mutate:
            mutate(rows)
        cm.write_csv(run.dir / "reliability_scores.csv", cm.contract_columns("c2_reliability_scores",
                                                                             "reliability_scores.csv"), rows)
        run.add_input(f"outputs/inference/{scored_id}/predictions.csv")
        run.add_output("reliability_scores.csv")
    return run.run_id
