"""A3: inference runs (src/classifier/infer.py) on synthetic data only.

A synthetic GSD-shaped ZIP, synthetic team JPEGs listed in a synthetic contract-3 export, a classifier trained on
CPU for two epochs, temporary folders for the config root and VG_DATA_ROOT, and a stub instead of Git. No real
dataset image, team or pilot photo, or downloaded weight is used, and nothing is written into the repository.
The config tests need no PyTorch; the inference tests are skipped (and reported as skipped) without it."""
import contextlib
import copy
import csv
import datetime as dt
import functools
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
import classifier_fixtures as fx                        # noqa: E402
from classifier.config import ConfigError, validate_inference_config   # noqa: E402
from foundation import common as cm                     # noqa: E402
from foundation import run_manifest as rm               # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
if HAVE_TORCH:
    import torch                                        # noqa: E402
    from PIL import Image                               # noqa: E402

    from classifier import contract1 as c1              # noqa: E402
    from classifier import infer                        # noqa: E402
    from classifier import model as cmodel              # noqa: E402
    from classifier import provenance as prov           # noqa: E402
    from classifier import train                        # noqa: E402

NOW = lambda: dt.datetime(2026, 12, 4, 9, 0, 0, tzinfo=dt.timezone.utc)
GIT = lambda root: ("0123456789abcdef0123456789abcdef01234567", False)
CLF_ID = "clf-20261204-090000-0a01"
COL_ID = "col-20261204-090000-0c01"
TEAM_CSV = f"outputs/collection_export/{COL_ID}/team_images.csv"
C1_COLUMNS = ["inference_run_id", "classifier_run_id", "image_id", "source", "split", "physical_item_id",
              "category_list_id", "true_label", "label_kind", "category_list_id_at_collection",
              "label_kind_at_collection", "condition", "pred_label", "top1_prob", "in_classifier_training", "fold",
              "preprocess_id", "checkpoint_sha256"]
# Synthetic team photos: (image_id, split, true_label, list at collection, kind at collection, colour)
TEAM = [("C-K-BANA-01_PLN_1", "team_dev", "Banana", "FXA-a", "known", (250, 230, 30)),
        ("C-K-BANA-01_PLN_2", "team_dev", "Banana", "FXA-a", "known", (245, 225, 40)),
        ("C-K-KIWI-01_PLN_1", "team_final", "Kiwi", "FXA-a", "known", (90, 140, 40)),
        ("C-U-TSTA-01_PLN_1", "team_final", "UNF:TST", "FXA-a", "unfamiliar", (120, 60, 160))]


def inference_config(**changes):
    cfg = {"classifier_run_id": CLF_ID, "input": {"source": "gsd", "splits": ["gsd_test"]},
           "batch_size": 4, "num_workers": 0, "device": "cpu"}
    for key, value in changes.items():
        if value is fx.DROP:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    return cfg


def write_inference_config(repo, cfg, name="synthetic.json"):
    rel = f"configs/inference/{name}"
    (Path(repo) / rel).parent.mkdir(parents=True, exist_ok=True)
    (Path(repo) / rel).write_bytes((json.dumps(cfg, indent=2) + "\n").encode("utf-8"))
    return rel


def repo_snapshot():
    return sorted((p.relative_to(REPO).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in REPO.rglob("*") if p.is_file() and not {".git", ".venv"} & set(p.relative_to(REPO).parts))


class InferenceConfigTest(unittest.TestCase):
    """configs/inference/<name>.json: every setting explicit, no preprocessing (it comes from the checkpoint)."""

    def refused(self, pattern, cfg):
        with self.assertRaisesRegex(ConfigError, pattern):
            validate_inference_config(cfg)

    def test_complete_gsd_and_team_configs_are_accepted(self):
        validate_inference_config(inference_config())
        validate_inference_config(inference_config(input={"source": "gsd", "splits": ["gsd_train", "gsd_val", "gsd_test"]}))
        validate_inference_config(inference_config(input={"source": "team", "team_images": TEAM_CSV}))

    def test_missing_unknown_and_malformed_settings_are_refused(self):
        cases = [("missing run", inference_config(classifier_run_id=fx.DROP), "classifier_run_id"),
                 ("bad run id", inference_config(classifier_run_id="inf-20261204-090000-0a01"), "classifier_run_id"),
                 ("unknown key", dict(inference_config(), preprocess={}), "preprocess"),
                 ("bad source", inference_config(input={"source": "pilot", "splits": ["gsd_test"]}), "input.source"),
                 ("pilot split", inference_config(input={"source": "gsd", "splits": ["pilot"]}), "splits"),
                 ("team split as gsd", inference_config(input={"source": "gsd", "splits": ["team_dev"]}), "splits"),
                 ("duplicate split", inference_config(input={"source": "gsd", "splits": ["gsd_test", "gsd_test"]}), "more than once"),
                 ("empty splits", inference_config(input={"source": "gsd", "splits": []}), "splits"),
                 ("team csv elsewhere", inference_config(input={"source": "team", "team_images": "team_images.csv"}), "team_images"),
                 ("team csv traversal", inference_config(input={"source": "team",
                                                                "team_images": f"outputs/collection_export/{COL_ID}/../x/team_images.csv"}), "team_images"),
                 ("extra input key", inference_config(input={"source": "gsd", "splits": ["gsd_test"], "x": 1}), "input.x"),
                 ("bool batch", inference_config(batch_size=True), "batch_size"),
                 ("batch above cap", inference_config(batch_size=257), "batch_size"),
                 ("workers above cap", inference_config(num_workers=9), "num_workers"),
                 ("bad device", inference_config(device="tpu"), "device"),
                 ("not an object", [], "object")]
        for name, cfg, pattern in cases:
            with self.subTest(name):
                self.refused(pattern, cfg)

    def test_approval_records_are_refused_as_not_implemented(self):
        self.refused("label_kind_approvals.*not implemented", dict(inference_config(), label_kind_approvals=[]))


@unittest.skipUnless(HAVE_TORCH, "PyTorch/torchvision not installed; A3 inference tests not run")
class InferenceRunTest(unittest.TestCase):
    """End-to-end inf runs on CPU from a synthetic classifier run, then the contract-1 and contract-4 validators."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.repo, cls.data = fx.make_roots(cls._tmp.name, real_images=True)
        (cls.repo / "configs/collection/allowed_values.json").write_bytes(json.dumps(
            {"status": "test-only values", "condition_codes": ["PLN"], "unfamiliar_codes": ["TST"]}).encode("utf-8"))
        (cls.repo / "configs/categories/FXA-b.csv").write_bytes(
            b"class_name,gsd_class_id\nBanana,6\nArla-Standard-Milk,50\n")         # a second synthetic list
        cls.before = repo_snapshot()
        cls.cfg_rel = fx.write_config(cls.repo, fx.config())
        train.run_training(cls.cfg_rel, data_root=cls.data, repo_root=cls.repo, git_info=GIT, now=NOW, rand=lambda: 0x0a01)
        cls.clf = prov.load_classifier_run(cls.data, CLF_ID, cls.repo)
        cls.make_team_export(cls.data, TEAM)
        cls.gsd_all = cls.infer(inference_config(input={"source": "gsd", "splits": ["gsd_train", "gsd_val", "gsd_test"]}),
                                0x1001, "gsd_all.json")
        cls.team = cls.infer(inference_config(input={"source": "team", "team_images": TEAM_CSV}), 0x1002, "team.json")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # --- helpers ---------------------------------------------------------------------------------------------
    @classmethod
    def infer(cls, cfg, rand, name):
        rel = write_inference_config(cls.repo, cfg, name)
        return infer.run_inference(rel, data_root=cls.data, repo_root=cls.repo, git_info=GIT, now=NOW, rand=lambda: rand)

    def attempt(self, cfg, rand, name="attempt.json"):
        """Run inference; return (exception or None, inference run folder or None)."""
        rel = write_inference_config(self.repo, cfg, name)
        try:
            infer.run_inference(rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW, rand=lambda: rand)
            err = None
        except Exception as ex:                         # noqa: BLE001 - the test inspects it
            err = ex
        d = self.data / "outputs" / "inference" / f"inf-20261204-090000-{rand:04x}"
        return err, (d if d.exists() else None)

    @classmethod
    def make_team_export(cls, data, team, col_id=COL_ID, rows_hook=None):
        """A synthetic contract-3 export: synthetic JPEGs and a col run whose manifest records team_images.csv."""
        cfg_rel = fx.write_config(cls.repo, {"note": "synthetic collection export"}, name=f"{col_id}.json")
        rows = []
        for k, (image_id, split, label, list_id, kind, colour) in enumerate(team):
            rel = f"team_photos/{col_id}/{image_id}.jpg"
            (data / rel).parent.mkdir(parents=True, exist_ok=True)
            (data / rel).write_bytes(fx.jpeg(colour, seed=5000 + k))
            rows.append({"col_run_id": col_id, "image_id": image_id, "physical_item_id": image_id.rsplit("_", 2)[0],
                         "split": split, "true_label": label, "category_list_id_at_collection": list_id,
                         "label_kind_at_collection": kind, "condition": "PLN", "relative_path": rel,
                         "sha256": hashlib.sha256((data / rel).read_bytes()).hexdigest(), "label_source": "synthetic",
                         "collector": "AA", "verifier": "BB", "captured_date": "2026-12-01"})
        if rows_hook:
            rows_hook(rows)
        stamp = dt.datetime.strptime(col_id[4:19], "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc)
        with rm.Run.start("collection_export", cfg_rel, data_root=data, repo_root=cls.repo, seeds={}, device="cpu",
                          git_info=GIT, now=lambda: stamp, run_id=col_id,
                          category_list_id=",".join(sorted({r["category_list_id_at_collection"] for r in rows}))) as run:
            cm.write_csv(run.dir / "team_images.csv", cm.contract_columns("c3_team_images", "team_images.csv"), rows)
            run.add_output("team_images.csv")

    def forge_classifier_run(self, rand, *, meta=None, fail=False, cfg_rel=None):
        """A classifier run copied from the trained one with a changed checkpoint metadata (all hashes valid)."""
        run_id = f"clf-20261204-090000-{rand:04x}"
        src = self.data / "outputs" / "classifier" / CLF_ID
        m = json.loads((src / "run_manifest.json").read_text(encoding="utf-8"))
        ts = json.loads(json.dumps(m["training_set"]).replace(CLF_ID, run_id))
        try:
            with rm.Run.start("classifier", cfg_rel or self.cfg_rel, data_root=self.data, repo_root=self.repo,
                              seeds=m["seeds"], device="cpu", git_info=GIT, now=NOW, run_id=run_id,
                              category_list_id=m["category_list_id"], training_set=ts) as run:
                for name in (prov.TRAINING_LIST, prov.SELECTION_LIST):
                    shutil.copyfile(src / name, run.dir / name)
                    run.add_output(name)
                model, old = cmodel.load_checkpoint(src / prov.CHECKPOINT)
                new_meta = dict(old, classifier_run_id=run_id)
                new_meta.update(meta or {})
                cmodel.save_checkpoint(run.dir / prov.CHECKPOINT, model, new_meta)
                run.add_output(prov.CHECKPOINT)
                cfg = json.loads((self.repo / (cfg_rel or self.cfg_rel)).read_text(encoding="utf-8"))
                run.add_input(cfg["dataset"]["gsd_path"])
                if fail:
                    raise RuntimeError("simulated failed classifier run")
        except RuntimeError:
            pass
        return run_id

    def rows(self, result):
        with open(result.run_dir / "predictions.csv", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def validator(self, script, *args):
        return subprocess.run([sys.executable, "-I", "-B", str(REPO / "validators" / script), *map(str, args)],
                              capture_output=True, text=True)

    # --- successful GSD inference ------------------------------------------------------------------------------
    def test_gsd_output_passes_the_contract_1_and_contract_4_validators(self):
        p = self.validator("validate_c1.py", self.gsd_all.run_dir, "--config-root", self.repo)
        self.assertEqual(p.returncode, 0, p.stdout)
        p = self.validator("validate_c4.py", self.gsd_all.run_dir / "run_manifest.json", "--data-root", self.data)
        self.assertEqual(p.returncode, 0, p.stdout)

    def test_predictions_have_the_exact_18_columns_and_one_row_per_image(self):
        with open(self.gsd_all.run_dir / "predictions.csv", encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh))
        self.assertEqual(header, C1_COLUMNS)
        self.assertEqual(header, cm.contract_columns("c1_predictions", "predictions.csv"))
        rows = self.rows(self.gsd_all)
        expected = [l.split(",")[0] for s in ("train", "val", "test") for l in fx.index_lines(s)]
        self.assertEqual([r["image_id"] for r in rows], expected)               # every image, in index order
        keys = [(r["inference_run_id"], r["image_id"]) for r in rows]
        self.assertEqual(len(keys), len(set(keys)))
        for col in ("inference_run_id", "classifier_run_id", "checkpoint_sha256", "category_list_id", "preprocess_id"):
            self.assertEqual(len({r[col] for r in rows}), 1, col)

    def test_in_classifier_training_is_exactly_the_recorded_training_set(self):
        rows = self.rows(self.gsd_all)
        marked = {r["image_id"] for r in rows if r["in_classifier_training"] == "true"}
        self.assertEqual(marked, set(self.clf.training_image_ids))
        self.assertEqual({r["in_classifier_training"] for r in rows}, {"true", "false"})
        by_id = {r["image_id"]: r for r in rows}
        self.assertTrue(self.clf.selection_image_ids)
        for i in self.clf.selection_image_ids:                                  # selection images are not training
            self.assertEqual(by_id[i]["in_classifier_training"], "false")
        self.assertEqual(self.gsd_all.selection_rows, len(self.clf.selection_image_ids))
        self.assertTrue(all(r["in_classifier_training"] == "false" for r in rows if r["split"] == "gsd_test"))

    def test_logits_features_and_top1_prob_match_the_checkpoint_model(self):
        arrays = cm.load_npz(self.gsd_all.run_dir / "arrays.npz")
        self.assertEqual(sorted(arrays), ["features", "image_id", "logits"])
        self.assertEqual((arrays["logits"].dtype, arrays["features"].dtype), (np.float32, np.float32))
        self.assertEqual(arrays["logits"].shape[1], len(self.clf.category_names))
        self.assertEqual(arrays["features"].shape[1], 512)
        index = {v: k for k, v in enumerate(arrays["image_id"].tolist())}
        model, meta = cmodel.load_checkpoint(self.data / self.clf.checkpoint_path)
        rows = self.rows(self.gsd_all)
        x = torch.stack([self.by_hand(self.zip_bytes(r["image_id"]), meta["preprocess"]) for r in rows])
        with torch.no_grad():
            want_logits, want_feats = cmodel.logits_and_features(model, x)
        for k, r in enumerate(rows):
            lg = arrays["logits"][index[r["image_id"]]]
            np.testing.assert_allclose(lg, want_logits[k].numpy(), atol=1e-4)
            np.testing.assert_allclose(arrays["features"][index[r["image_id"]]], want_feats[k].numpy(), atol=1e-4)
            e = np.exp(lg.astype(np.float64) - lg.max())
            self.assertAlmostEqual(float(r["top1_prob"]), float((e / e.sum()).max()), delta=1e-6)
            self.assertEqual(r["pred_label"], self.clf.category_names[int(np.argmax(lg))])

    def test_labels_kinds_provenance_and_blank_team_fields_for_gsd_rows(self):
        rows = self.rows(self.gsd_all)
        for r in rows:
            self.assertEqual((r["source"], r["fold"]), ("gsd", ""))
            self.assertEqual(r["split"], {"train": "gsd_train", "val": "gsd_val", "test": "gsd_test"}[r["image_id"].split("/")[0]])
            self.assertEqual(r["label_kind"], "unfamiliar" if r["true_label"] == "Arla-Standard-Milk" else "known")
            for f in ("physical_item_id", "category_list_id_at_collection", "label_kind_at_collection", "condition"):
                self.assertEqual(r[f], "")
            self.assertEqual(r["checkpoint_sha256"], self.clf.checkpoint_sha256)
            self.assertEqual(r["classifier_run_id"], CLF_ID)
            self.assertEqual(r["preprocess_id"], fx.preprocess()["preprocess_id"])
        m = json.loads((self.gsd_all.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["stage"], m["status"], m["classifier_run_id"]), ("inference", "ok", CLF_ID))
        self.assertEqual(m["upstream_run_ids"], [CLF_ID])
        ckpt = [i for i in m["inputs"] if i["path"].startswith(f"outputs/classifier/{CLF_ID}/")
                and i["sha256"] == self.clf.checkpoint_sha256]
        self.assertEqual([i["path"] for i in ckpt], [self.clf.checkpoint_path])
        clf_m = json.loads((self.data / "outputs/classifier" / CLF_ID / "run_manifest.json").read_text(encoding="utf-8"))
        zip_in = [i for i in clf_m["inputs"] if i["path"] == fx.GSD_REL]
        self.assertIn(zip_in[0], m["inputs"])                                   # the classifier's own dataset bytes
        self.assertEqual(m["config"], json.loads((self.repo / "configs/inference/gsd_all.json").read_text(encoding="utf-8")))

    def test_transform_is_rebuilt_from_the_checkpoint_not_the_training_config(self):
        """The training config file is replaced by one with other preprocessing; inference must not notice."""
        original = (self.repo / self.cfg_rel).read_bytes()
        try:
            fx.write_config(self.repo, fx.config(preprocess=fx.preprocess(normalize=None)))
            with mock.patch.object(infer.train, "make_transform", wraps=infer.train.make_transform) as spy:
                result = self.infer(inference_config(), 0x1003, "rebuild.json")
            pre = cmodel.load_checkpoint(self.data / self.clf.checkpoint_path)[1]["preprocess"]
            self.assertEqual(spy.call_args_list, [mock.call(pre, train=False)])
        finally:
            (self.repo / self.cfg_rel).write_bytes(original)
        self.assertEqual(json.loads((result.run_dir / "run_manifest.json").read_text(encoding="utf-8"))["status"], "ok")

    def test_rerun_of_the_same_checkpoint_gives_identical_predictions(self):
        """Same checkpoint, same images, CPU: identical logits bytes, pred_label and top1_prob (the configurable
        tolerance PV-14 is not decided; identical results satisfy any tolerance)."""
        again = self.infer(inference_config(input={"source": "gsd", "splits": ["gsd_train", "gsd_val", "gsd_test"]}),
                           0x1004, "gsd_again.json")
        a, b = self.rows(self.gsd_all), self.rows(again)
        self.assertEqual([(r["image_id"], r["pred_label"], r["top1_prob"]) for r in a],
                         [(r["image_id"], r["pred_label"], r["top1_prob"]) for r in b])
        la = cm.load_npz(self.gsd_all.run_dir / "arrays.npz")
        lb = cm.load_npz(again.run_dir / "arrays.npz")
        self.assertEqual(la["logits"].tobytes(), lb["logits"].tobytes())

    def test_two_worker_processes_give_identical_outputs(self):
        """DataLoader workers (spawned on Windows) for GSD and team inputs: same rows, same logits bytes."""
        for rand, inp, base in ((0x1101, {"source": "gsd", "splits": ["gsd_train", "gsd_val", "gsd_test"]}, self.gsd_all),
                                (0x1102, {"source": "team", "team_images": TEAM_CSV}, self.team)):
            result = self.infer(inference_config(input=inp, num_workers=2), rand, f"workers{rand}.json")
            with self.subTest(source=inp["source"]):
                strip = lambda rows: [{k: v for k, v in r.items() if k != "inference_run_id"} for r in rows]
                self.assertEqual(strip(self.rows(result)), strip(self.rows(base)))
                self.assertEqual(cm.load_npz(result.run_dir / "arrays.npz")["logits"].tobytes(),
                                 cm.load_npz(base.run_dir / "arrays.npz")["logits"].tobytes())

    def test_another_batch_size_agrees_closely_but_not_always_bit_for_bit(self):
        """Measured on CPU: batches of [3, 1] instead of [4] can change the last float digits of the logits. So
        bit-identical reruns need the same batch_size; across batch sizes the agreement is to about 1e-6. This
        records the behaviour for the PV-14 tolerance decision; it does not choose the tolerance."""
        result = self.infer(inference_config(input={"source": "team", "team_images": TEAM_CSV}, batch_size=3),
                            0x1103, "batch3.json")
        a = cm.load_npz(result.run_dir / "arrays.npz")["logits"]
        b = cm.load_npz(self.team.run_dir / "arrays.npz")["logits"]
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)
        self.assertEqual([r["pred_label"] for r in self.rows(result)], [r["pred_label"] for r in self.rows(self.team)])

    # --- successful team inference -------------------------------------------------------------------------
    def test_team_output_passes_the_validators_and_copies_the_collection_fields(self):
        p = self.validator("validate_c1.py", self.team.run_dir, "--config-root", self.repo)
        self.assertEqual(p.returncode, 0, p.stdout)
        p = self.validator("validate_c4.py", self.team.run_dir / "run_manifest.json", "--data-root", self.data)
        self.assertEqual(p.returncode, 0, p.stdout)
        rows = self.rows(self.team)
        self.assertEqual([r["image_id"] for r in rows], [t[0] for t in TEAM])
        for r, (image_id, split, label, list_id, kind, _) in zip(rows, TEAM):
            self.assertEqual((r["source"], r["split"], r["true_label"], r["condition"]), ("team", split, label, "PLN"))
            self.assertEqual(r["physical_item_id"], image_id.rsplit("_", 2)[0])
            self.assertEqual((r["category_list_id_at_collection"], r["label_kind_at_collection"]), (list_id, kind))
            self.assertEqual(r["label_kind"], kind)                             # same list: same kind
            self.assertEqual(r["in_classifier_training"], "false")
        m = json.loads((self.team.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["upstream_run_ids"], [CLF_ID, COL_ID])
        paths = {i["path"] for i in m["inputs"]}
        self.assertIn(TEAM_CSV, paths)
        self.assertTrue({f"team_photos/{COL_ID}/{t[0]}.jpg" for t in TEAM} <= paths)

    def test_different_collection_list_without_a_kind_change_passes(self):
        col = "col-20261204-090100-0c02"
        self.make_team_export(self.data, [("C-K-BANA-02_PLN_1", "team_dev", "Banana", "FXA-b", "known", (250, 230, 30))], col)
        result = self.infer(inference_config(input={"source": "team",
                                                     "team_images": f"outputs/collection_export/{col}/team_images.csv"}),
                            0x1005, "team_b.json")
        row = self.rows(result)[0]
        self.assertEqual((row["category_list_id"], row["category_list_id_at_collection"], row["label_kind"]),
                         ("FXA-a", "FXA-b", "known"))

    def test_label_kind_change_stops_at_the_review_gate_with_evidence_and_no_contract_1_files(self):
        col = "col-20261204-090200-0c03"
        self.make_team_export(self.data, [("C-K-MILK-01_PLN_1", "team_dev", "Arla-Standard-Milk", "FXA-b", "known",
                                           (240, 240, 250))], col)
        cfg = inference_config(input={"source": "team", "team_images": f"outputs/collection_export/{col}/team_images.csv"})
        err, run_dir = self.attempt(cfg, 0x1006)
        self.assertIsInstance(err, c1.ProvenanceReviewRequired)
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), ["label_kind_changes.csv", "run_manifest.json"])
        with open(run_dir / "label_kind_changes.csv", encoding="utf-8", newline="") as fh:
            self.assertEqual(list(csv.DictReader(fh)), [{"image_id": "C-K-MILK-01_PLN_1", "true_label": "Arla-Standard-Milk",
                                                         "from_list": "FXA-b", "from_kind": "known",
                                                         "to_list": "FXA-a", "to_kind": "unfamiliar"}])
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "failed")
        self.assertIn(f"outputs/inference/{run_dir.name}/label_kind_changes.csv", {o["path"] for o in m["outputs"]})

    # --- refusals before any inference run folder ------------------------------------------------------------
    def test_missing_or_failed_classifier_run_is_refused(self):
        failed = self.forge_classifier_run(0x0b01, fail=True)
        for rand, run_id, pattern in ((0x2001, "clf-20261204-090000-ffff", "cannot read the run manifest"),
                                      (0x2002, failed, "status 'failed'")):
            err, run_dir = self.attempt(inference_config(classifier_run_id=run_id), rand)
            with self.subTest(run_id):
                self.assertIsInstance(err, prov.ProvenanceError)
                self.assertRegex(str(err), pattern)
                self.assertIsNone(run_dir)

    def test_changed_checkpoint_is_refused(self):
        path = self.data / self.clf.checkpoint_path
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\0")
            err, run_dir = self.attempt(inference_config(), 0x2003)
        finally:
            path.write_bytes(original)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), "checkpoint.pt no longer matches")
        self.assertIsNone(run_dir)

    def test_checkpoint_changed_between_verification_and_loading_is_refused(self):
        real = prov.load_classifier_run
        path = self.data / self.clf.checkpoint_path
        original = path.read_bytes()

        def verify_then_change(*args, **kwargs):
            run = real(*args, **kwargs)
            path.write_bytes(original + b"\0")
            return run
        try:
            with mock.patch.object(infer.prov, "load_classifier_run", verify_then_change):
                err, run_dir = self.attempt(inference_config(), 0x2004)
        finally:
            path.write_bytes(original)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertIsNone(run_dir)

    def test_any_changed_classifier_output_is_refused(self):
        """Review finding: every recorded output of the classifier run is re-hashed, not only the checkpoint."""
        path = self.data / "outputs/classifier" / CLF_ID / "training_log.csv"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n")
            err, run_dir = self.attempt(inference_config(), 0x2009)
        finally:
            path.write_bytes(original)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), "training_log.csv no longer matches")
        self.assertIsNone(run_dir)

    def test_training_list_changed_after_verification_fails_the_run_without_contract_1_files(self):
        """Review finding: in_classifier_training comes from the list bytes verified first; the input record must
        be of those same bytes."""
        real = prov.load_classifier_run
        path = self.data / "outputs/classifier" / CLF_ID / prov.TRAINING_LIST
        original = path.read_bytes()

        def verify_then_change(*args, **kwargs):
            run = real(*args, **kwargs)
            path.write_bytes(original + b"train/Fruit/Kiwi/Kiwi_001.jpg,gsd_train,Kiwi\n")
            return run
        try:
            with mock.patch.object(infer.prov, "load_classifier_run", verify_then_change):
                err, run_dir = self.attempt(inference_config(), 0x200a)
        finally:
            path.write_bytes(original)
        self.assertRegex(str(err), "changed after it was read")
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), ["run_manifest.json"])

    def test_changed_category_list_is_refused(self):
        path = self.repo / "configs/categories/FXA-a.csv"
        original = path.read_bytes()
        try:
            path.write_bytes(b"class_name,gsd_class_id\nBanana,6\nGolden-Delicious,0\nKiwi,7\n")   # same names, new order
            err, run_dir = self.attempt(inference_config(), 0x2005)
        finally:
            path.write_bytes(original)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), "category list FXA-a has changed")
        self.assertIsNone(run_dir)

    def test_preprocessing_mismatch_or_unsupported_schema_is_refused(self):
        cases = {0x0b02: ({"preprocess_schema": "vg-preprocess-0"}, "preprocess_schema"),
                 0x0b03: ({"preprocess": fx.preprocess(exif_transpose=True)}, "preprocess block .* differs"),
                 0x0b04: ({"preprocess": fx.preprocess(resize={"shorter_side": 0, "interpolation": "bilinear"})},
                          "preprocess"),
                 0x0b05: ({"classifier_run_id": CLF_ID}, "classifier_run_id"),
                 0x0b06: ({"category_names": ["Banana", "Golden-Delicious", "Kiwi"]}, "category"),
                 0x0b07: ({"architecture": "resnet50"}, "architecture")}
        for k, (rand, (meta, pattern)) in enumerate(cases.items()):
            run_id = self.forge_classifier_run(rand, meta=meta)
            err, run_dir = self.attempt(inference_config(classifier_run_id=run_id), 0x2100 + k)
            with self.subTest(meta=meta):
                self.assertIsInstance(err, prov.ProvenanceError)
                self.assertRegex(str(err), pattern)
                self.assertIsNone(run_dir)
        ok = self.forge_classifier_run(0x0b0f)                                  # control: the forge itself is sound
        err, run_dir = self.attempt(inference_config(classifier_run_id=ok), 0x21ff)
        self.assertIsNone(err)

    def test_dataset_file_other_than_the_classifier_recorded_is_refused(self):
        zip_path = self.data / fx.GSD_REL
        original = zip_path.read_bytes()
        try:
            zip_path.write_bytes(original + b"\0")
            err, run_dir = self.attempt(inference_config(), 0x2006)
        finally:
            zip_path.write_bytes(original)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), "is not the file classifier run .* recorded")
        self.assertIsNone(run_dir)

    def test_preprocess_id_naming_another_spec_in_another_run_is_refused(self):
        """A run made outside train.py (so its own check never ran) reuses the ID for another spec."""
        other_cfg = fx.write_config(self.repo, fx.config(preprocess=fx.preprocess(exif_transpose=True)), name="clash.json")
        other = self.forge_classifier_run(0x0b20, cfg_rel=other_cfg)
        try:
            err, run_dir = self.attempt(inference_config(), 0x2007)
        finally:                                                                # the clash would block later tests
            shutil.rmtree(self.data / "outputs" / "classifier" / other)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), f"synthetic-test-v1.*different preprocess block.*{other}")
        self.assertIsNone(run_dir)

    def test_team_photo_is_checked_against_its_sha256_when_it_is_read(self):
        rel = f"team_photos/{COL_ID}/{TEAM[0][0]}.jpg"
        good = hashlib.sha256((self.data / rel).read_bytes()).hexdigest()
        ds = infer._TeamPhotos(self.data, [(rel, good), (rel, "0" * 64)], lambda im: im.size)
        self.assertEqual(ds[0], (40, 40))
        with self.assertRaisesRegex(RuntimeError, "changed after team_images.csv was checked"):
            ds[1]

    def test_team_photo_changed_after_validation_fails_the_run_without_contract_1_files(self):
        real = infer._validate_c3
        col = "col-20261204-090600-0e02"
        self.make_team_export(self.data, TEAM[:2], col)
        photo = self.data / f"team_photos/{col}/{TEAM[1][0]}.jpg"

        def validate_then_change(*args):
            report = real(*args)
            photo.write_bytes(fx.jpeg((1, 2, 3), seed=1))
            return report
        with mock.patch.object(infer, "_validate_c3", validate_then_change):
            err, run_dir = self.attempt(inference_config(input={"source": "team", "team_images":
                                                                f"outputs/collection_export/{col}/team_images.csv"}), 0x2008)
        self.assertRegex(str(err), "changed after it was read")
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), ["run_manifest.json"])

    def test_malformed_config_is_refused(self):
        err, run_dir = self.attempt(inference_config(input={"source": "gsd", "splits": ["gsd_test", "gsd_test"]}), 0x2201)
        self.assertIsInstance(err, ConfigError)
        self.assertIsNone(run_dir)

    def test_invalid_team_exports_are_refused(self):
        def duplicate(rows):
            rows.append(dict(rows[0]))

        def pilot(rows):
            rows[0].update(image_id="P-K-BANA-01_PLN_1", physical_item_id="P-K-BANA-01")

        def wrong_hash(rows):
            rows[0]["sha256"] = "0" * 64

        def corrupt_photo(rows):
            (self.data / rows[0]["relative_path"]).write_bytes(b"\xff\xd8\xffnot really a jpeg")
            rows[0]["sha256"] = hashlib.sha256(b"\xff\xd8\xffnot really a jpeg").hexdigest()
        for k, (hook, pattern) in enumerate(((duplicate, "image_id_unique"), (pilot, "no_pilot"),
                                             (wrong_hash, "sha256_file"), (corrupt_photo, "jpeg_integrity"))):
            col = f"col-20261204-0904{k:02d}-0d0{k}"
            self.make_team_export(self.data, TEAM[:2], col, rows_hook=hook)
            cfg = inference_config(input={"source": "team", "team_images": f"outputs/collection_export/{col}/team_images.csv"})
            err, run_dir = self.attempt(cfg, 0x2300 + k)
            with self.subTest(hook.__name__):
                self.assertIsInstance(err, prov.ProvenanceError)
                self.assertIn(pattern, str(err))
                self.assertIsNone(run_dir)

    def test_team_export_not_recorded_by_an_ok_collection_run_is_refused(self):
        col = "col-20261204-090500-0e01"
        self.make_team_export(self.data, TEAM[:1], col)
        csv_path = self.data / f"outputs/collection_export/{col}/team_images.csv"
        original = csv_path.read_bytes()
        try:
            csv_path.write_bytes(original.replace(b"team_dev", b"team_final"))    # edited after the export
            err, run_dir = self.attempt(inference_config(input={"source": "team", "team_images":
                                                                f"outputs/collection_export/{col}/team_images.csv"}), 0x2401)
        finally:
            csv_path.write_bytes(original)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), "team_images.csv .*recorded")
        self.assertIsNone(run_dir)

    def test_cuda_without_a_usable_device_is_refused(self):
        if torch.cuda.is_available():
            self.skipTest("a CUDA device is present; this test covers machines without one")
        err, run_dir = self.attempt(inference_config(device="cuda"), 0x2501)
        self.assertRegex(str(err), "no usable CUDA")
        self.assertIsNone(run_dir)

    # --- failures inside a run ------------------------------------------------------------------------------
    def test_undecodable_dataset_image_fails_the_run_without_contract_1_files(self):
        broken_zip = "datasets/gsd_placeholder.zip"
        fx.make_gsd_zip(self.data / broken_zip, real_images=False)               # index files fine, images not JPEGs
        cfg_rel = fx.write_config(self.repo, fx.config(dataset={"gsd_path": broken_zip}), name="placeholder.json")
        run_id = self.forge_classifier_run(0x0b10, cfg_rel=cfg_rel)
        err, run_dir = self.attempt(inference_config(classifier_run_id=run_id), 0x2601)
        self.assertIsNotNone(err)
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), ["run_manifest.json"])
        self.assertEqual(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["status"], "failed")

    def test_dataset_changed_during_inference_fails_the_run_without_contract_1_files(self):
        real = infer._predict
        zip_path = self.data / fx.GSD_REL
        original = zip_path.read_bytes()

        def predict_then_change(*args, **kwargs):
            out = real(*args, **kwargs)
            zip_path.write_bytes(original + b"\0")
            return out
        try:
            with mock.patch.object(infer, "_predict", predict_then_change):
                err, run_dir = self.attempt(inference_config(), 0x2602)
        finally:
            zip_path.write_bytes(original)
        self.assertRegex(str(err), "changed while")
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), ["run_manifest.json"])

    def test_final_manifest_check_failing_after_contract_1_files_were_written_leaves_no_usable_files(self):
        """Investigation B: predictions.csv changes after write_predictions recorded it (same rows, different bytes),
        so the final contract-4 check fails. validate_c1 does not read the manifest status or output hashes, so any
        contract-1 files left behind would still pass it; none may be left."""
        real = infer.c1.write_predictions

        def write_then_touch(run, preds):
            real(run, preds)
            with open(Path(run.dir) / "predictions.csv", "ab") as fh:
                fh.write(b"\n")
        with mock.patch.object(infer.c1, "write_predictions", write_then_touch):
            err, run_dir = self.attempt(inference_config(), 0x2801)
        self.assertIsInstance(err, rm.ManifestError)
        self.assertIn("C4.output_sha256", str(err))
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), ["run_manifest.json"])
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["status"], m["outputs"]), ("failed", []))
        p = self.validator("validate_c1.py", run_dir, "--config-root", self.repo)
        self.assertEqual(p.returncode, 1, p.stdout)

    def test_review_gate_exception_survives_a_finalization_failure(self):
        """The FZ-12 review-gate exception (which infer.main reports specially) must not be replaced when the
        failed run's manifest also fails its final check."""
        col = "col-20261204-090700-0c07"
        self.make_team_export(self.data, [("C-K-MILK-02_PLN_1", "team_dev", "Arla-Standard-Milk", "FXA-b", "known",
                                           (240, 240, 250))], col)
        real = rm.check_manifest

        def failing_check(m, data_root, manifest_path=None):
            rep = real(m, data_root, manifest_path)
            if m.get("stage") == "inference" and m.get("status") == "failed":    # the final check, not Run.start's
                rep.error("C4.simulated", "simulated final-check failure")
            return rep
        cfg = inference_config(input={"source": "team", "team_images": f"outputs/collection_export/{col}/team_images.csv"})
        with mock.patch.object(rm, "check_manifest", failing_check):
            err, run_dir = self.attempt(cfg, 0x2802)
        self.assertIsInstance(err, c1.ProvenanceReviewRequired)
        self.assertIn("C4.simulated", "\n".join(getattr(err, "__notes__", [])))
        # FZ-12 policy A (approved): the CSV is removed with the other recorded outputs, the manifest says so, and the
        # complete change information stays on the exception for the calling code.
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["status"], m["outputs"]), ("failed", []))
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), ["run_manifest.json"])
        self.assertEqual(err.changes, [{"image_id": "C-K-MILK-02_PLN_1", "true_label": "Arla-Standard-Milk",
                                        "from_list": "FXA-b", "from_kind": "known", "to_list": "FXA-a",
                                        "to_kind": "unfamiliar"}])

    # --- FZ-12 policy A (approved): what the command line says about label_kind_changes.csv ----------------------
    def review_gate_cli(self, rand, fail_final_check):
        """Run the real command line on an export whose only row changes label_kind (Git stubbed, fixed run ID)."""
        col = "col-20261204-091000-0d10"
        if not (self.data / "outputs/collection_export" / col).exists():
            self.make_team_export(self.data, [("C-K-MILK-03_PLN_1", "team_dev", "Arla-Standard-Milk", "FXA-b", "known",
                                               (240, 240, 250))], col)
        rel = write_inference_config(self.repo, inference_config(
            input={"source": "team", "team_images": f"outputs/collection_export/{col}/team_images.csv"}), f"cli{rand}.json")
        real = rm.check_manifest

        def failing_check(m, data_root, manifest_path=None):
            rep = real(m, data_root, manifest_path)
            if m.get("stage") == "inference" and m.get("status") == "failed":    # the final check, not Run.start's
                rep.error("C4.simulated", "simulated final-check failure")
            return rep
        stub = functools.partial(infer.run_inference, git_info=GIT, now=NOW, rand=lambda: rand)
        out = io.StringIO()
        with contextlib.ExitStack() as stack, redirect_stderr(out):
            stack.enter_context(mock.patch.object(infer, "run_inference", stub))
            if fail_final_check:
                stack.enter_context(mock.patch.object(rm, "check_manifest", failing_check))
            code = infer.main(["--config", rel, "--data-root", str(self.data), "--repo-root", str(self.repo)])
        return code, out.getvalue(), self.data / "outputs" / "inference" / f"inf-20261204-090000-{rand:04x}"

    def test_review_gate_cli_points_to_the_kept_csv_when_finalization_succeeds(self):
        code, err, run_dir = self.review_gate_cli(0x3002, fail_final_check=False)
        self.assertEqual(code, 1)
        self.assertIn(f"label_kind_changes.csv (1 changed row) is in the failed run folder {run_dir.name}", err)
        self.assertNotIn("NOTE:", err)
        csv_bytes = (run_dir / "label_kind_changes.csv").read_bytes()
        self.assertEqual(csv_bytes, b"image_id,true_label,from_list,from_kind,to_list,to_kind\n"
                                    b"C-K-MILK-03_PLN_1,Arla-Standard-Milk,FXA-b,known,FXA-a,unfamiliar\n")
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "failed")
        self.assertEqual(m["outputs"], [{"path": f"outputs/inference/{run_dir.name}/label_kind_changes.csv",
                                         "sha256": hashlib.sha256(csv_bytes).hexdigest()}])

    def test_review_gate_cli_is_truthful_when_finalization_also_fails(self):
        code, err, run_dir = self.review_gate_cli(0x3001, fail_final_check=True)
        self.assertEqual(code, 1)
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), ["run_manifest.json"])
        self.assertEqual(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["outputs"], [])
        self.assertNotIn("is in the failed run folder", err)                   # never claims a file that is gone
        self.assertIn(f"label_kind_changes.csv is NOT in the failed run folder {run_dir.name} (see NOTE below", err)
        self.assertNotIn("C-K-MILK-03_PLN_1", err)                              # rows are not printed by default
        self.assertIn("This command cannot show the 1 changed row", err)        # what a CLI user does NOT have
        self.assertIn("receives it as ProvenanceReviewRequired.changes", err)   # what a library caller does have
        self.assertNotIn("1 changed row are", err)                              # singular grammar
        self.assertIn("rerun this command", err)
        self.assertIn("NOTE: run manifest finalization also failed", err)       # why the CSV is gone

    def test_review_gate_cli_never_invents_a_cause_for_a_missing_csv(self):
        """If the CSV is missing and no finalization NOTE explains it, the message must not claim a cause."""
        empty = self.data / "outputs" / "inference" / "inf-20261204-090000-3003"
        empty.mkdir(parents=True)
        changes = [{"image_id": f"C-K-MILK-0{k}_PLN_1", "true_label": "Arla-Standard-Milk", "from_list": "FXA-b",
                    "from_kind": "known", "to_list": "FXA-a", "to_kind": "unfamiliar"} for k in (4, 5)]

        def gate(*args, **kwargs):
            ex = c1.ProvenanceReviewRequired(changes)
            ex.run_dir = empty
            raise ex
        out = io.StringIO()
        with mock.patch.object(infer, "run_inference", gate), redirect_stderr(out):
            code = infer.main(["--config", "configs/inference/x.json", "--data-root", str(self.data)])
        err = out.getvalue()
        self.assertEqual(code, 1)
        self.assertIn(f"label_kind_changes.csv is NOT in the failed run folder {empty.name}.", err)
        self.assertNotIn("final manifest check", err)
        self.assertNotIn("NOTE", err)
        self.assertIn("This command cannot show the 2 changed rows", err)
        self.assertIn("receives them as ProvenanceReviewRequired.changes", err)

    def test_cli_shows_the_finalization_note_for_any_failed_run(self):
        """Patch 1 attaches a finalization failure to the run's own exception as a note; the general error handler
        of the command line must print it too, not only the FZ-12 handler."""
        rel = write_inference_config(self.repo, inference_config(), "cli_note.json")
        real = rm.check_manifest

        def failing_check(m, data_root, manifest_path=None):
            rep = real(m, data_root, manifest_path)
            if m.get("stage") == "inference" and m.get("status") == "failed":    # the final check, not Run.start's
                rep.error("C4.simulated", "simulated final-check failure")
            return rep

        def crash(run, preds):
            raise RuntimeError("simulated failure writing contract 1")
        stub = functools.partial(infer.run_inference, git_info=GIT, now=NOW, rand=lambda: 0x3004)
        out = io.StringIO()
        with mock.patch.object(infer, "run_inference", stub), mock.patch.object(rm, "check_manifest", failing_check), \
                mock.patch.object(infer.c1, "write_predictions", crash), redirect_stderr(out):
            code = infer.main(["--config", rel, "--data-root", str(self.data), "--repo-root", str(self.repo)])
        err = out.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("ERROR: RuntimeError: simulated failure writing contract 1", err)
        self.assertIn("NOTE: run manifest finalization also failed: ManifestError: [C4.simulated]", err)

    def test_checkpoint_fine_tune_must_match_the_classifier_run_config(self):
        """Provenance: the checkpoint's fine_tune metadata must agree with model.fine_tune in the classifier run's
        recorded config (the same way the preprocess block is compared)."""
        run_id = self.forge_classifier_run(0x0b30, meta={"fine_tune": "head_only"})   # config says "full"
        err, run_dir = self.attempt(inference_config(classifier_run_id=run_id), 0x2901)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), "fine_tune")
        self.assertIsNone(run_dir)

    def test_recorded_fine_tune_comes_from_the_run_config_and_consistent_runs_still_load(self):
        """config_fine_tune is model.fine_tune of the classifier run's recorded config (here "full", set by the
        synthetic config); a run whose config AND checkpoint both say head_only is consistent and still runs."""
        recorded = json.loads((self.data / "outputs/classifier" / CLF_ID / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(recorded["config"]["model"]["fine_tune"], "full")
        self.assertEqual(self.clf.config_fine_tune, "full")
        head_cfg = fx.write_config(self.repo, fx.config(model={"architecture": "resnet18", "initial_weights": {"source": "none"},
                                                              "fine_tune": "head_only"}), name="head_only.json")
        run_id = self.forge_classifier_run(0x0b31, meta={"fine_tune": "head_only"}, cfg_rel=head_cfg)
        self.assertEqual(prov.load_classifier_run(self.data, run_id, self.repo).config_fine_tune, "head_only")
        err, run_dir = self.attempt(inference_config(classifier_run_id=run_id), 0x2902)
        self.assertIsNone(err)
        self.assertEqual(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["status"], "ok")

    def test_failed_collection_export_run_is_refused_and_left_unchanged(self):
        """M1: a contract-3 export whose collection_export manifest says status failed is never used, and the
        refusal touches neither the export nor its photos."""
        col = "col-20261204-090800-0c08"
        self.make_team_export(self.data, TEAM[:2], col)
        folder = self.data / "outputs" / "collection_export" / col
        manifest = folder / "run_manifest.json"
        m = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "ok")                                     # a valid export until now
        m["status"] = "failed"
        manifest.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

        def snapshot():
            files = [p for p in list(folder.rglob("*")) + list((self.data / "team_photos" / col).rglob("*")) if p.is_file()]
            return {p.relative_to(self.data).as_posix(): p.read_bytes() for p in files}
        before = snapshot()
        err, run_dir = self.attempt(inference_config(input={"source": "team", "team_images":
                                                            f"outputs/collection_export/{col}/team_images.csv"}), 0x2a01)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), f"not the manifest of an ok collection_export run {col}")
        self.assertIsNone(run_dir)
        self.assertEqual(snapshot(), before)

    def test_selection_image_list_is_recorded_as_an_inference_input_with_its_exact_hash(self):
        """M2: every inference run records the classifier's selection list (path and sha256 of the actual file)."""
        sel_path = f"outputs/classifier/{CLF_ID}/selection_images.csv"
        on_disk = hashlib.sha256((self.data / sel_path).read_bytes()).hexdigest()
        clf_m = json.loads((self.data / "outputs/classifier" / CLF_ID / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(clf_m["training_set"]["selection_set"]["image_list"], {"path": sel_path, "sha256": on_disk})
        for name, result in (("gsd", self.gsd_all), ("team", self.team)):
            with self.subTest(source=name):
                m = json.loads((result.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual([i for i in m["inputs"] if i["path"] == sel_path], [{"path": sel_path, "sha256": on_disk}])

    def forge_overlapping_run(self, rand):
        """A classifier run copied from the trained one whose selection list also lists one training image. Every
        hash and count is consistent, so load_classifier_run reaches its overlap check."""
        run_id = f"clf-20261204-090000-{rand:04x}"
        src = self.data / "outputs" / "classifier" / CLF_ID
        m = json.loads((src / "run_manifest.json").read_text(encoding="utf-8"))
        train_bytes = (src / "training_images.csv").read_bytes()
        image_id, _, class_name = train_bytes.decode("utf-8").splitlines()[1].split(",")
        sel_bytes = (src / "selection_images.csv").read_bytes() + f"{image_id},gsd_val,{class_name}\n".encode("utf-8")
        ts = json.loads(json.dumps(m["training_set"]).replace(CLF_ID, run_id))
        ts["selection_set"]["image_list"]["sha256"] = hashlib.sha256(sel_bytes).hexdigest()
        ts["selection_set"]["image_count"] += 1
        with rm.Run.start("classifier", self.cfg_rel, data_root=self.data, repo_root=self.repo, seeds=m["seeds"],
                          device="cpu", git_info=GIT, now=NOW, run_id=run_id, category_list_id=m["category_list_id"],
                          training_set=ts) as run:
            (run.dir / "training_images.csv").write_bytes(train_bytes)
            run.add_output("training_images.csv")
            (run.dir / "selection_images.csv").write_bytes(sel_bytes)
            run.add_output("selection_images.csv")
            model, old = cmodel.load_checkpoint(src / "checkpoint.pt")
            cmodel.save_checkpoint(run.dir / "checkpoint.pt", model, dict(old, classifier_run_id=run_id))
            run.add_output("checkpoint.pt")
            run.add_input(fx.GSD_REL)
        self.assertEqual(json.loads((run.dir / "run_manifest.json").read_text(encoding="utf-8"))["status"], "ok")
        return run_id, image_id

    def test_image_in_both_the_training_and_selection_lists_is_refused(self):
        """M3: an adversarial run (consistent hashes, counts and output records) listing one image in both lists."""
        run_id, overlap = self.forge_overlapping_run(0x0b40)
        with self.assertRaisesRegex(prov.ProvenanceError, "both the training and selection lists"):
            prov.load_classifier_run(self.data, run_id, self.repo)
        err, run_dir = self.attempt(inference_config(classifier_run_id=run_id), 0x2a03)
        self.assertIsInstance(err, prov.ProvenanceError)
        self.assertRegex(str(err), "both the training and selection lists")
        self.assertIsNone(run_dir)

    def test_inference_run_folders_and_files_are_write_once(self):
        cfg = inference_config()
        err, first = self.attempt(cfg, 0x2701)
        self.assertIsNone(err)
        before = {p.name: p.read_bytes() for p in first.iterdir()}
        err, _ = self.attempt(cfg, 0x2701)                                       # same run ID again
        self.assertIsInstance(err, FileExistsError)
        self.assertEqual({p.name: p.read_bytes() for p in first.iterdir()}, before)

    def test_command_line_reports_problems_without_a_traceback(self):
        rel = write_inference_config(self.repo, inference_config(classifier_run_id="clf-20261204-090000-ffff"), "cli.json")
        err = io.StringIO()
        with redirect_stderr(err):
            code = infer.main(["--config", rel, "--data-root", str(self.data), "--repo-root", str(self.repo)])
        self.assertEqual(code, 1)
        self.assertTrue(err.getvalue().startswith("ERROR"), err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_nothing_was_written_into_the_repository(self):
        self.assertEqual(repo_snapshot(), self.before)

    # --- helpers for the expected values --------------------------------------------------------------------
    def zip_bytes(self, image_id):
        from classifier.gsd import GSDSource
        with GSDSource(self.data / fx.GSD_REL) as src:
            return src.read_bytes(image_id)

    @staticmethod
    def by_hand(jpeg, pre):
        """The preprocess steps written out with Pillow and numpy (independent of make_transform)."""
        with Image.open(io.BytesIO(jpeg)) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = pre["resize"]["shorter_side"]
            size = (s, int(s * h / w)) if w <= h else (int(s * w / h), s)
            im = im.resize(size, Image.Resampling.BILINEAR)
            c = pre["crop"]["center"]
            left, top = int(round((im.size[0] - c) / 2.0)), int(round((im.size[1] - c) / 2.0))
            im = im.crop((left, top, left + c, top + c))
            a = np.asarray(im, dtype=np.float32) / 255.0
        mean, std = np.array(pre["normalize"]["mean"], np.float32), np.array(pre["normalize"]["std"], np.float32)
        return torch.from_numpy(((a - mean) / std).transpose(2, 0, 1).copy())


if __name__ == "__main__":
    unittest.main()
