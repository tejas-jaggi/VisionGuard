"""Regression test: the REAL collection exporter's output read by the REAL classifier inference (synthetic only).

The inference tests build their team exports by hand (test_classifier_infer.make_team_export), and the exporter
tests never pass their output on, so nothing else runs export() -> run_inference() end to end. Everything here is
synthetic (fixture photos, a synthetic GSD ZIP, a synthetic classifier run) in a temporary folder; a stub replaces Git.

Rows. The collection fixture has 13 manifest rows: 4 items x (1 ID-card photo + 2 item photos) + 1 rejected take, so
the exporter writes 8 item photos. Under the classifier fixture's list FXA-a, the 4 Granny-Smith and Yellow-Onion
photos change label_kind (known in FX4-a, unfamiliar in FXA-a), and FZ-12 rightly stops such a run for review (that
path is tested in test_classifier_infer). This test keeps the two items whose kind is the same under both lists,
Banana (known) and ZZAA (unfamiliar): 7 manifest rows, 4 exported photos. No category list, contract or policy is
changed."""
import csv
import datetime as dt
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
import classifier_fixtures as clf_fx                    # noqa: E402
import collection_fixtures as col_fx                    # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
if HAVE_TORCH:
    from classifier import infer                        # noqa: E402
    from classifier import provenance as prov           # noqa: E402
    from classifier import train                        # noqa: E402
    from collection import export_team_images as ex     # noqa: E402

NOW = lambda: dt.datetime(2026, 12, 4, 9, 0, 0, tzinfo=dt.timezone.utc)
GIT = lambda root: ("0123456789abcdef0123456789abcdef01234567", False)
CLF_ID = "clf-20261204-090000-0a01"
COL_ID = "col-20261204-090000-0c01"
KEPT_ITEMS = ("C-K-BANA-01", "C-U-ZZAA-01")             # same label_kind under FX4-a and FXA-a (see the docstring)
COPIED = ("image_id", "physical_item_id", "split", "true_label", "condition", "category_list_id_at_collection",
          "label_kind_at_collection")                   # contract-3 fields that contract 1 carries over unchanged


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipUnless(HAVE_TORCH, "PyTorch/torchvision not installed; export-to-inference test not run")
class ExportToInferenceTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        ws = col_fx.Workspace(cls._tmp.name)
        ws.rows = [r for r in ws.rows if r["item_id"] in KEPT_ITEMS]
        allowed = ws.config_root / "configs" / "collection" / "allowed_values.json"
        saved = allowed.read_bytes()
        try:                                            # both fixtures use <tmp>/repo and <tmp>/data; make_roots
            cls.repo, cls.data = clf_fx.make_roots(cls._tmp.name, real_images=True)   # rewrites the collection
        finally:                                        # allowed values, so the exporter's own values are restored
            allowed.write_bytes(saved)
        if (cls.repo, cls.data) != (ws.config_root, ws.data_root):
            raise RuntimeError("the two fixtures no longer share one config root and data root")
        cls.manifest = ws.write()
        train.run_training(clf_fx.write_config(cls.repo, clf_fx.config()), data_root=cls.data, repo_root=cls.repo,
                           git_info=GIT, now=NOW, rand=lambda: 0x0a01)
        cls.export_dir = cls.export(0x0c01)
        cls.csv_rel = f"outputs/collection_export/{COL_ID}/team_images.csv"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # --- helpers ---------------------------------------------------------------------------------------------
    @classmethod
    def export(cls, rand):
        return ex.export(cls.manifest, cls.data, config_root=cls.repo, out=io.StringIO(), git_info=GIT, now=NOW,
                         rand=lambda: rand)

    def infer(self, csv_rel, rand):
        """Run inference on one export; return (result or exception, inference run folder or None)."""
        rel = f"configs/inference/e2e-{rand:04x}.json"
        cfg = {"classifier_run_id": CLF_ID, "input": {"source": "team", "team_images": csv_rel},
               "batch_size": 4, "num_workers": 0, "device": "cpu"}
        (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / rel).write_bytes((json.dumps(cfg, indent=2) + "\n").encode("utf-8"))
        try:
            outcome = infer.run_inference(rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW,
                                          rand=lambda: rand)
        except Exception as e:                          # noqa: BLE001 - the test inspects it
            outcome = e
        run_dir = self.data / "outputs" / "inference" / f"inf-20261204-090000-{rand:04x}"
        return outcome, (run_dir if run_dir.exists() else None)

    @staticmethod
    def rows(path):
        with open(path, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    @staticmethod
    def manifest_of(folder):
        return json.loads((Path(folder) / "run_manifest.json").read_text(encoding="utf-8"))

    @staticmethod
    def snapshot(folder):
        return {p.relative_to(folder).as_posix(): p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}

    def validator(self, script, *args):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "validators" / script), *map(str, args)],
                           capture_output=True, text=True)
        return p.returncode, p.stdout

    # --- the tests ---------------------------------------------------------------------------------------------
    def test_real_export_is_accepted_by_inference_with_matching_provenance(self):
        export_rows = self.rows(self.data / self.csv_rel)
        self.assertEqual(len(export_rows), 4)
        self.assertEqual({r["physical_item_id"] for r in export_rows}, set(KEPT_ITEMS))
        em = self.manifest_of(self.export_dir)
        csv_sha = sha256(self.data / self.csv_rel)
        self.assertEqual((em["stage"], em["run_id"], em["status"]), ("collection_export", COL_ID, "ok"))
        self.assertEqual(em["outputs"], [{"path": self.csv_rel, "sha256": csv_sha}])

        result, run_dir = self.infer(self.csv_rel, 0x1001)
        self.assertIsInstance(result, infer.InferenceResult, repr(result))
        self.assertEqual((result.run_dir.name, result.rows), (run_dir.name, 4))
        im = self.manifest_of(run_dir)
        self.assertEqual((im["status"], im["classifier_run_id"], im["upstream_run_ids"]), ("ok", CLF_ID, [CLF_ID, COL_ID]))
        inputs = {i["path"]: i["sha256"] for i in im["inputs"]}
        self.assertEqual(inputs[self.csv_rel], csv_sha)                     # the exact CSV the exporter recorded
        for r in export_rows:                                               # and every exported photo, by hash
            self.assertEqual(inputs[r["relative_path"]], r["sha256"])

        preds = self.rows(run_dir / "predictions.csv")
        self.assertEqual([p["image_id"] for p in preds], [r["image_id"] for r in export_rows])
        for p, r in zip(preds, export_rows):
            with self.subTest(p["image_id"]):
                self.assertEqual({k: p[k] for k in COPIED}, {k: r[k] for k in COPIED})
                self.assertEqual((p["source"], p["category_list_id"], p["category_list_id_at_collection"]),
                                 ("team", clf_fx.LIST_ID, col_fx.LIST_ID))
                self.assertEqual(p["label_kind"], p["label_kind_at_collection"])
                self.assertEqual(p["in_classifier_training"], "false")
        self.assertEqual(sorted({p["label_kind"] for p in preds}), ["known", "unfamiliar"])

        for script, args in (("validate_c3.py", (self.data / self.csv_rel, "--data-root", self.data,
                                                 "--config-root", self.repo)),
                             ("validate_c4.py", (self.export_dir / "run_manifest.json", "--data-root", self.data)),
                             ("validate_c1.py", (run_dir, "--config-root", self.repo)),
                             ("validate_c4.py", (run_dir / "run_manifest.json", "--data-root", self.data))):
            with self.subTest(script):
                code, out = self.validator(script, *args)
                self.assertEqual(code, 0, out)

    def test_real_export_copied_under_another_run_id_is_refused(self):
        """infer._team_inputs requires the manifest's run_id to equal the folder's collection run id; no other test
        covers that branch. A real export folder copied (or renamed) under another id is the realistic case."""
        other = "col-20261204-090000-0c02"
        copy = self.data / "outputs" / "collection_export" / other
        shutil.copytree(self.export_dir, copy)
        before = (self.snapshot(copy), self.snapshot(self.export_dir))
        err, run_dir = self.infer(f"outputs/collection_export/{other}/team_images.csv", 0x1002)
        self.assertIsInstance(err, prov.ProvenanceError, repr(err))
        self.assertIn(f"is not the manifest of an ok collection_export run {other}", str(err))
        self.assertIsNone(run_dir)
        self.assertEqual((self.snapshot(copy), self.snapshot(self.export_dir)), before)

    def test_real_export_that_failed_its_self_check_is_refused(self):
        """The exporter's own failure path keeps team_images.csv, with a valid hash, as failure evidence and marks
        the run failed, so only the status check keeps it out of inference. test_classifier_infer covers the status
        check with a hand-edited manifest; this covers the state the real exporter leaves behind."""
        real_validate = ex.validate_c3.validate

        def self_check_fails(csv_path, *args, **kwargs):
            report = real_validate(csv_path, *args, **kwargs)
            report.error("C3.synthetic", "self-check failure injected by the test")
            return report
        with mock.patch.object(ex.validate_c3, "validate", self_check_fails):
            with self.assertRaisesRegex(RuntimeError, "fails contract 3"):
                self.export(0x0c03)
        failed_id = "col-20261204-090000-0c03"
        folder = self.data / "outputs" / "collection_export" / failed_id
        rel = f"outputs/collection_export/{failed_id}/team_images.csv"
        m = self.manifest_of(folder)
        self.assertEqual(m["status"], "failed")
        self.assertEqual(m["outputs"], [{"path": rel, "sha256": sha256(self.data / rel)}])   # kept as evidence

        before = self.snapshot(folder)
        err, run_dir = self.infer(rel, 0x1003)
        self.assertIsInstance(err, prov.ProvenanceError, repr(err))
        self.assertIn(f"is not the manifest of an ok collection_export run {failed_id}", str(err))
        self.assertIsNone(run_dir)
        self.assertEqual(self.snapshot(folder), before)


if __name__ == "__main__":
    unittest.main()
