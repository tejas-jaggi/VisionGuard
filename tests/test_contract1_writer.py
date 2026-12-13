"""Tests for the contract-1 builder and writer (src/classifier/contract1.py), workstream A3 groundwork.

Synthetic logits and features stand in for model outputs (no model, no torch). The written files are
checked with the existing contract-1 and contract-4 validators. Everything is written to temporary
folders, with a stub instead of Git."""
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from classifier import contract1 as c1                  # noqa: E402
from classifier.gsd import GSDImage                     # noqa: E402
from foundation import run_manifest as rm               # noqa: E402

NOW = lambda: dt.datetime(2026, 12, 2, 9, 0, 0, tzinfo=dt.timezone.utc)
GIT = lambda root: ("0123456789abcdef0123456789abcdef01234567", False)
CLF = "clf-20261201-153000-a1f3"
INF = "inf-20261202-090000-00c1"
NAMES = ["Golden-Delicious", "Banana", "Kiwi"]
CKPT = b"synthetic checkpoint bytes"
CKPT_SHA = hashlib.sha256(CKPT).hexdigest()


def gsd(image_id, split, name):
    return c1.ImageRecord.from_gsd(GSDImage(image_id, split, 0, 0, name))


def team(image_id, split, label, at_list, at_kind, item=None, cond="PLN"):
    return c1.ImageRecord.from_team_row({
        "image_id": image_id, "physical_item_id": item or image_id.rsplit("_", 2)[0], "split": split,
        "true_label": label, "category_list_id_at_collection": at_list, "label_kind_at_collection": at_kind,
        "condition": cond})


RECORDS = [gsd("train/Fruit/Apple/Golden-Delicious/Golden-Delicious_001.jpg", "gsd_train", "Golden-Delicious"),
           gsd("val/Fruit/Banana/Banana_001.jpg", "gsd_val", "Banana"),
           gsd("test/Fruit/Kiwi/Kiwi_001.jpg", "gsd_test", "Kiwi"),
           gsd("test/Packages/Milk/Arla-Standard-Milk/Arla-Standard-Milk_001.jpg", "gsd_test", "Arla-Standard-Milk"),
           team("C-K-BANA-01_PLN_1", "team_dev", "Banana", "FXC-a", "known"),
           team("C-U-ZZAA-01_PLN_1", "team_final", "UNF:ZZAA", "FXC-a", "unfamiliar")]
TRAINING = {RECORDS[0].image_id}


class _Base(unittest.TestCase):
    """Shared synthetic setup: a temporary repository-like config root and VG_DATA_ROOT."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.repo, self.data = base / "repo", base / "data"
        for rel, text in {"configs/categories/FXC-a.csv": "class_name,gsd_class_id\nGolden-Delicious,0\nBanana,6\nKiwi,7\n",
                          "configs/categories/FXC-b.csv": "class_name,gsd_class_id\nGolden-Delicious,0\nBanana,6\n",
                          "configs/classifier/fx-inference.json": '{"note": "synthetic test config"}\n',
                          "configs/collection/allowed_values.json": json.dumps(
                              {"status": "test-only values", "condition_codes": ["PLN", "CLT", "HND", "BAG"],
                               "unfamiliar_codes": ["ZZAA"]})}.items():
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_bytes(text.encode("utf-8"))
        ckpt = self.data / "outputs" / "classifier" / CLF / "model.bin"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(CKPT)
        rng = np.random.default_rng(0)
        self.logits = rng.normal(size=(len(RECORDS), len(NAMES))).astype(np.float32)
        self.features = rng.normal(size=(len(RECORDS), 8)).astype(np.float32)

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, records=RECORDS, logits=None, features=None, **kw):
        args = dict(category_list_id="FXC-a", config_root=self.repo, inference_run_id=INF, classifier_run_id=CLF,
                    checkpoint_sha256=CKPT_SHA, preprocess_id="fx-preprocess-v1", training_image_ids=TRAINING)
        args.update(kw)
        if "category_list_sha256" not in args:          # the hash the classifier run recorded (here: the file as it is)
            f = Path(args["config_root"]) / "configs" / "categories" / f"{args['category_list_id']}.csv"
            args["category_list_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else "0" * 64
        return c1.build_predictions(records, self.logits if logits is None else logits,
                                    self.features if features is None else features, **args)

    def start_run(self, rand=0x00c1, **extra):
        return rm.Run.start("inference", "configs/classifier/fx-inference.json", repo_root=self.repo, data_root=self.data,
                            seeds={"numpy": 0}, device="cpu", git_info=GIT, now=NOW, rand=lambda: rand,
                            category_list_id="FXC-a", classifier_run_id=CLF, upstream_run_ids=[CLF], **extra)

    def write_run(self, preds):
        with self.start_run() as run:
            run.add_input(f"outputs/classifier/{CLF}/model.bin")
            c1.write_predictions(run, preds)
        return run.dir

    def validate(self, name, *args):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "validators" / name), *map(str, args)],
                           capture_output=True, text=True)
        return p.returncode, p.stdout


class Contract1Test(_Base):

    # --- valid output ------------------------------------------------------------------------------
    def test_written_run_passes_the_contract_1_and_contract_4_validators(self):
        run_dir = self.write_run(self.build())
        code, out = self.validate("validate_c1.py", run_dir, "--config-root", self.repo)
        self.assertEqual(code, 0, out)
        code, out = self.validate("validate_c4.py", run_dir / "run_manifest.json", "--data-root", self.data)
        self.assertEqual(code, 0, out)
        self.assertNotIn(b"\r", (run_dir / "predictions.csv").read_bytes())

    def test_prediction_fields_follow_the_logits_and_the_list(self):
        rows = self.build().rows
        for r, lg in zip(rows, self.logits):
            self.assertEqual(r["pred_label"], NAMES[int(np.argmax(lg))])
            e = np.exp(lg.astype(np.float64) - lg.max())
            self.assertAlmostEqual(float(r["top1_prob"]), float((e / e.sum()).max()), places=7)
        self.assertEqual([r["label_kind"] for r in rows], ["known", "known", "known", "unfamiliar", "known", "unfamiliar"])
        self.assertEqual({r["inference_run_id"] for r in rows} | {r["classifier_run_id"] for r in rows}, {INF, CLF})

    def test_in_classifier_training_is_true_only_for_the_recorded_training_set(self):
        rows = self.build().rows
        self.assertEqual([r["in_classifier_training"] for r in rows], ["true"] + ["false"] * 5)

    def test_gsd_rows_leave_team_fields_blank_and_team_rows_copy_collection_fields(self):
        rows = self.build().rows
        self.assertEqual({r["physical_item_id"] + r["condition"] + r["category_list_id_at_collection"] for r in rows[:4]}, {""})
        self.assertEqual((rows[4]["physical_item_id"], rows[4]["condition"], rows[4]["category_list_id_at_collection"],
                          rows[4]["label_kind_at_collection"]), ("C-K-BANA-01", "PLN", "FXC-a", "known"))

    def test_arrays_are_float32_and_aligned_with_the_rows(self):
        p = self.build()
        self.assertEqual(p.arrays["image_id"].tolist(), [r["image_id"] for r in p.rows])
        self.assertEqual((p.arrays["logits"].dtype, p.arrays["features"].dtype), (np.float32, np.float32))

    def test_fold_is_written_when_given(self):
        self.assertEqual({r["fold"] for r in self.build(fold=2).rows}, {"2"})
        self.assertEqual({r["fold"] for r in self.build().rows}, {""})

    # --- refusals ------------------------------------------------------------------------------------
    def assert_refused(self, pattern, **kw):
        with self.assertRaises(c1.Contract1Error) as ctx:
            self.build(**kw)
        self.assertRegex(str(ctx.exception), pattern)

    def test_gsd_test_or_team_image_in_the_training_set_is_refused(self):
        self.assert_refused("gsd_test image .* training set", training_image_ids={RECORDS[2].image_id})
        self.assert_refused("team image .* training set", training_image_ids={RECORDS[4].image_id})

    def test_pilot_split_and_source_split_mismatch_are_refused(self):
        bad = c1.ImageRecord("x.jpg", "gsd", "pilot", "Banana")
        self.assert_refused("split 'pilot' is not allowed", records=RECORDS[:1] + [bad], logits=self.logits[:2],
                            features=self.features[:2])
        bad = c1.ImageRecord("y.jpg", "gsd", "team_dev", "Banana")
        self.assert_refused("does not match split", records=RECORDS[:1] + [bad], logits=self.logits[:2],
                            features=self.features[:2])

    def test_array_shape_and_value_problems_are_refused(self):
        self.assert_refused("logits width 2 != category list length 3", logits=self.logits[:, :2])
        self.assert_refused("rows", logits=self.logits[:3])
        nan = self.logits.copy()
        nan[1, 1] = np.nan
        self.assert_refused("NaN or infinity", logits=nan)
        self.assert_refused("features", features=self.features[:, :0])

    def test_duplicate_image_ids_are_refused(self):
        self.assert_refused("duplicate image_id", records=RECORDS[:5] + [RECORDS[0]])

    def test_bad_identifiers_are_refused(self):
        self.assert_refused("run_id code 'clf' does not match stage 'inference'", inference_run_id=CLF)
        self.assert_refused("checkpoint_sha256", checkpoint_sha256="abc")
        self.assert_refused("preprocess_id", preprocess_id="")
        self.assert_refused("category_list_id", category_list_id="../x")
        self.assert_refused("no valid category file", category_list_id="NOPE")

    def test_team_row_with_missing_collection_fields_is_refused(self):
        bad = team("C-K-BANA-02_PLN_1", "team_dev", "Banana", "", "known")
        self.assert_refused("category_list_id_at_collection", records=RECORDS[:5] + [bad])

    # --- provenance gate (FZ-12) -------------------------------------------------------------------------
    def test_same_list_with_a_different_kind_is_a_hard_failure(self):
        bad = team("C-K-BANA-02_PLN_1", "team_dev", "Banana", "FXC-a", "unfamiliar")
        with self.assertRaises(c1.Contract1Error) as ctx:
            self.build(records=RECORDS[:5] + [bad])
        self.assertNotIsInstance(ctx.exception, c1.ProvenanceReviewRequired)
        self.assertIn("same list FXC-a", str(ctx.exception))

    def test_different_list_without_a_kind_change_passes_the_validator(self):
        moved = team("C-K-GOLD-01_PLN_1", "team_dev", "Golden-Delicious", "FXC-b", "known")
        run_dir = self.write_run(self.build(records=RECORDS[:5] + [moved]))
        code, out = self.validate("validate_c1.py", run_dir, "--config-root", self.repo)
        self.assertEqual(code, 0, out)

    def test_kind_change_stops_for_review_and_lists_the_changed_rows(self):
        kiwi = team("C-K-KIWI-01_PLN_1", "team_final", "Kiwi", "FXC-b", "unfamiliar")
        with self.assertRaises(c1.ProvenanceReviewRequired) as ctx:
            self.build(records=RECORDS[:5] + [kiwi])
        self.assertEqual(ctx.exception.changes, [{"image_id": "C-K-KIWI-01_PLN_1", "true_label": "Kiwi",
                                                  "from_list": "FXC-b", "from_kind": "unfamiliar",
                                                  "to_list": "FXC-a", "to_kind": "known"}])
        out_dir = self.data / "failed_run"
        out_dir.mkdir()
        c1.write_label_kind_changes(out_dir, ctx.exception.changes)
        self.assertEqual((out_dir / "label_kind_changes.csv").read_text(encoding="utf-8").splitlines(),
                         ["image_id,true_label,from_list,from_kind,to_list,to_kind",
                          "C-K-KIWI-01_PLN_1,Kiwi,FXC-b,unfamiliar,FXC-a,known"])

    # --- review follow-ups: inputs the validator would reject are refused before anything is written ----
    def test_class_names_come_from_the_category_file_in_file_order(self):
        (self.repo / "configs" / "categories" / "FXC-r.csv").write_bytes(
            b"class_name,gsd_class_id\nKiwi,7\nBanana,6\nGolden-Delicious,0\n")
        rows = self.build(category_list_id="FXC-r", records=RECORDS[:4], logits=self.logits[:4],
                          features=self.features[:4]).rows
        order = ["Kiwi", "Banana", "Golden-Delicious"]
        self.assertEqual([r["pred_label"] for r in rows], [order[int(np.argmax(lg))] for lg in self.logits[:4]])

    def test_bad_label_kind_at_collection_is_refused_not_sent_to_review(self):
        bad = team("C-K-BANA-02_PLN_1", "team_dev", "Banana", "FXC-b", "Known")
        with self.assertRaises(c1.Contract1Error) as ctx:
            self.build(records=RECORDS[:5] + [bad])
        self.assertNotIsInstance(ctx.exception, c1.ProvenanceReviewRequired)
        self.assertIn("label_kind_at_collection 'Known'", str(ctx.exception))

    def test_team_rows_follow_the_same_rules_as_the_validator(self):
        cases = {"both team_dev and team_final": team("C-K-BANA-01_CLT_1", "team_final", "Banana", "FXC-a", "known"),
                 "must be <physical_item_id>_<condition>_<take>": team("C-K-BANA-02_PLN_1.jpg", "team_dev", "Banana",
                                                                      "FXC-a", "known", item="C-K-BANA-02"),
                 "must look like C-K-BANA-01": team("BANANA_PLN_1", "team_dev", "Banana", "FXC-a", "known", item="BANANA"),
                 "condition 'XYZ'": team("C-K-BANA-03_XYZ_1", "team_dev", "Banana", "FXC-a", "known", cond="XYZ"),
                 "not UNF:<code> with a configured code": team("C-U-QQQQ-01_PLN_1", "team_final", "UNF:QQQQ",
                                                               "FXC-a", "unfamiliar"),
                 "K item C-K-ZZAA-01 has unfamiliar label": team("C-K-ZZAA-01_PLN_1", "team_final", "UNF:ZZAA",
                                                                  "FXC-a", "unfamiliar"),
                 "U item C-U-BANA-09 needs a UNF:<code> label": team("C-U-BANA-09_PLN_1", "team_dev", "Banana",
                                                                     "FXC-a", "known")}
        for pattern, bad in cases.items():
            with self.subTest(pattern):
                self.assert_refused(re.escape(pattern), records=RECORDS[:5] + [bad])

    def test_numpy_integer_fold_is_accepted_and_bool_is_not(self):
        self.assertEqual({r["fold"] for r in self.build(fold=np.int64(3)).rows}, {"3"})
        self.assert_refused("fold", fold=True)

    def test_empty_input_is_refused(self):
        self.assert_refused("no records", records=[], logits=self.logits[:0], features=self.features[:0])

    def test_predictions_must_belong_to_the_run_they_are_written_into(self):
        cases = [(0x0a01, dict(inference_run_id="inf-20261202-090000-0bad"), "inference_run_id"),
                 (0x0a02, dict(classifier_run_id="clf-20261130-120000-0bad"), "classifier_run_id"),
                 (0x0a03, dict(category_list_id="FXC-b", records=RECORDS[:4], logits=self.logits[:4, :2],
                               features=self.features[:4]), "category_list_id")]
        for rand, change, pattern in cases:
            change.setdefault("inference_run_id", f"inf-20261202-090000-{rand:04x}")
            preds = self.build(**change)
            with self.subTest(pattern), self.assertRaisesRegex(ValueError, pattern):
                with self.start_run(rand=rand) as run:
                    run.add_input(f"outputs/classifier/{CLF}/model.bin")
                    c1.write_predictions(run, preds)
            self.assertFalse((run.dir / "predictions.csv").exists())
            self.assertFalse((run.dir / "arrays.npz").exists())

    def test_predictions_cannot_be_written_into_a_run_of_another_stage(self):
        preds = self.build()
        with self.assertRaisesRegex(ValueError, "stage"):
            with rm.Run.start("classifier", "configs/classifier/fx-inference.json", repo_root=self.repo,
                              data_root=self.data, seeds={}, device="cpu", git_info=GIT, now=NOW, rand=lambda: 0x0a04,
                              category_list_id="FXC-a", training_set={"splits": ["gsd_train"]}) as run:
                run.add_input(f"outputs/classifier/{CLF}/model.bin")
                c1.write_predictions(run, preds)
        self.assertFalse((run.dir / "predictions.csv").exists())

    # --- write-once -----------------------------------------------------------------------------------------
    def test_existing_contract_1_files_are_never_overwritten(self):
        preds = self.build()
        with self.assertRaises(FileExistsError):
            with self.start_run() as run:
                run.add_input(f"outputs/classifier/{CLF}/model.bin")
                (run.dir / "predictions.csv").write_bytes(b"earlier output\n")
                c1.write_predictions(run, preds)
        self.assertEqual((run.dir / "predictions.csv").read_bytes(), b"earlier output\n")
        self.assertFalse((run.dir / "arrays.npz").exists())

    # --- failure part-way through writing never leaves a misleading run --------------------------------
    def test_checkpoint_input_must_be_recorded_before_writing(self):
        preds = self.build()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            with self.start_run() as run:
                c1.write_predictions(run, preds)
        self.assertEqual(sorted(p.name for p in run.dir.iterdir()), ["run_manifest.json"])

    def test_failure_writing_the_second_file_removes_the_first(self):
        preds = self.build()
        with mock.patch.object(c1.cm, "save_npz", side_effect=OSError("disk full")), self.assertRaises(OSError):
            with self.start_run() as run:
                run.add_input(f"outputs/classifier/{CLF}/model.bin")
                c1.write_predictions(run, preds)
        self.assertEqual(sorted(p.name for p in run.dir.iterdir()), ["run_manifest.json"])
        m = json.loads((run.dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["status"], m["outputs"]), ("failed", []))

    def test_failure_recording_outputs_removes_the_files_and_the_partial_record(self):
        preds = self.build()
        with self.assertRaisesRegex(OSError, "cannot hash"):
            with self.start_run() as run:
                run.add_input(f"outputs/classifier/{CLF}/model.bin")
                original, calls = run.add_output, []

                def flaky(name):
                    calls.append(name)
                    if len(calls) == 2:
                        raise OSError("cannot hash arrays.npz")
                    original(name)
                run.add_output = flaky
                c1.write_predictions(run, preds)
        self.assertEqual(sorted(p.name for p in run.dir.iterdir()), ["run_manifest.json"])
        m = json.loads((run.dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["status"], m["outputs"]), ("failed", []))


    # --- second review follow-ups ---------------------------------------------------------------------------
    def test_training_ids_are_checked_even_for_images_not_predicted_in_this_run(self):
        for ids, pattern in (({"test/Fruit/Kiwi/Kiwi_009.jpg"}, "gsd_test"),
                             ({"C-K-BANA-09_PLN_1"}, "not a GSD train or val index path"),
                             ({"GroceryStoreDataset-master/dataset/train/Fruit/Banana/Banana_001.jpg"},
                              "not a GSD train or val index path"),
                             ("train/Fruit/Apple/Golden-Delicious/Golden-Delicious_001.jpg", "collection of image IDs")):
            with self.subTest(ids):
                self.assert_refused(pattern, training_image_ids=ids)

    def test_run_carrying_label_kind_approvals_is_refused(self):
        preds = self.build()
        approvals = [{"path": "configs/approvals/label_kind_changes_FXC-b_to_FXC-a.csv", "sha256": "0" * 64}]
        with self.assertRaisesRegex(ValueError, "label_kind_approvals"):
            with self.start_run(label_kind_approvals=approvals) as run:
                run.add_input(f"outputs/classifier/{CLF}/model.bin")
                c1.write_predictions(run, preds)
        self.assertFalse((run.dir / "predictions.csv").exists())

    def test_writing_after_the_run_finished_is_refused(self):
        preds = self.build()
        with self.start_run() as run:
            run.add_input(f"outputs/classifier/{CLF}/model.bin")
        with self.assertRaisesRegex(ValueError, "already finished"):
            c1.write_predictions(run, preds)
        self.assertFalse((run.dir / "predictions.csv").exists())

    def test_category_file_must_come_from_the_run_repository_and_be_unchanged(self):
        other = Path(self._tmp.name) / "other_root"
        for rel in ("configs/categories/FXC-a.csv", "configs/collection/allowed_values.json"):
            (other / rel).parent.mkdir(parents=True, exist_ok=True)
            (other / rel).write_bytes((self.repo / rel).read_bytes())
        for rand, (root, pattern) in enumerate(((other, "config root"), (self.repo, "changed since")), start=0x0b01):
            preds = self.build(config_root=root, inference_run_id=f"inf-20261202-090000-{rand:04x}")
            if pattern == "changed since":
                (self.repo / "configs/categories/FXC-a.csv").write_bytes(
                    b"class_name,gsd_class_id\nBanana,6\nGolden-Delicious,0\nKiwi,7\n")
            with self.subTest(pattern), self.assertRaisesRegex(ValueError, pattern):
                with self.start_run(rand=rand) as run:
                    run.add_input(f"outputs/classifier/{CLF}/model.bin")
                    c1.write_predictions(run, preds)
            self.assertFalse((run.dir / "predictions.csv").exists())

    def test_forged_or_altered_predictions_are_refused(self):
        import dataclasses

        def leak(p):                                      # mark a gsd_test row as trained on
            return dataclasses.replace(p, rows=tuple({**r, "in_classifier_training": "true"} if r["split"] == "gsd_test"
                                                     else dict(r) for r in p.rows))

        def reseal(p):                                    # hand-built with a made-up seal
            return c1.Predictions(**(vars(p) | {"seal": "0" * 64}))

        def reopen(p):                                    # arrays made writable again and changed
            p.arrays["logits"].flags.writeable = True
            p.arrays["logits"][:] = 0
            return p
        for rand, alter in enumerate((leak, reseal, reopen), start=0x0c01):
            preds = alter(self.build(inference_run_id=f"inf-20261202-090000-{rand:04x}"))
            with self.subTest(alter.__name__), self.assertRaisesRegex(ValueError, "not built by build_predictions"):
                with self.start_run(rand=rand) as run:
                    run.add_input(f"outputs/classifier/{CLF}/model.bin")
                    c1.write_predictions(run, preds)
            self.assertFalse((run.dir / "predictions.csv").exists())

    def test_category_names_and_hash_come_from_one_snapshot_of_the_file(self):
        preds = self.build()
        data = (self.repo / "configs/categories/FXC-a.csv").read_bytes()
        self.assertEqual(preds.category_sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual({r["pred_label"] for r in preds.rows} <= set(NAMES), True)

    def test_category_file_must_be_the_one_the_classifier_was_trained_with(self):
        self.assert_refused("not the category list the classifier was trained with", category_list_sha256="1" * 64)

    def test_unhashable_training_ids_are_a_listed_problem(self):
        self.assert_refused("collection of image IDs", training_image_ids=[["train/Fruit/Banana/Banana_001.jpg"]])

    def test_built_predictions_cannot_be_modified(self):
        preds = self.build()
        with self.assertRaises(TypeError):
            preds.rows[2]["in_classifier_training"] = "true"
        with self.assertRaises(TypeError):
            preds.arrays["logits"] = preds.arrays["logits"][:, :2]
        with self.assertRaises(ValueError):
            preds.arrays["logits"][0, 0] = 1.0

    def test_cleanup_keeps_going_and_reraises_the_original_error(self):
        preds = self.build()
        real_unlink = Path.unlink

        def locked(path, missing_ok=False):
            if path.name == "predictions.csv":
                raise PermissionError("file is locked by another process")
            return real_unlink(path, missing_ok=missing_ok)
        with mock.patch.object(c1.cm, "save_npz", side_effect=OSError("disk full")), \
                mock.patch.object(Path, "unlink", locked), self.assertRaisesRegex(OSError, "disk full"):
            with self.start_run() as run:
                run.add_input(f"outputs/classifier/{CLF}/model.bin")
                c1.write_predictions(run, preds)
        self.assertFalse((run.dir / "arrays.npz").exists())

    def test_label_kind_changes_file_is_created_exclusively(self):
        out_dir = self.data / "failed_run2"
        out_dir.mkdir()
        (out_dir / "label_kind_changes.csv").write_bytes(b"earlier\n")
        with self.assertRaises(FileExistsError):
            c1.write_label_kind_changes(out_dir, [])
        self.assertEqual((out_dir / "label_kind_changes.csv").read_bytes(), b"earlier\n")

# --- rule-by-rule parity with validators/validate_c1.py ----------------------------------------------------
# Each case: the writer refuses the bad input before writing anything, AND the contract-1 validator rejects the
# equivalent hand-written file with the named check. `bad_input` changes the writer's inputs; `bad_file` changes
# the rows/arrays of a valid output. Rules the writer cannot violate by construction are listed in the module
# docstring of src/classifier/contract1.py (single run/checkpoint/list per file, computed label_kind, pred_label,
# top1_prob, npz ID match, value formats of computed fields).
def _swap(i, rec):
    return lambda recs: recs[:i] + [rec] + recs[i + 1:]


def _rows(**changes):                       # change one field on one row: _rows(row=4, condition="")
    def f(rows, arrays):
        i = changes.pop("row")
        rows[i].update(changes)
        if "image_id" in changes:
            arrays["image_id"][i] = changes["image_id"]
    return f


def _all_rows(**changes):
    def f(rows, arrays):
        for r in rows:
            r.update(changes)
    return f


def _extra(rec_row):                        # append one team row (+ matching array rows) to the file
    def f(rows, arrays):
        rows.append(dict(rows[4], **rec_row))
        arrays["image_id"] = np.append(arrays["image_id"], rec_row["image_id"])
        arrays["logits"] = np.vstack([arrays["logits"], arrays["logits"][4:5]])
        arrays["features"] = np.vstack([arrays["features"], arrays["features"][4:5]])
    return f


def _nan(rows, arrays):
    arrays["logits"] = arrays["logits"].copy()
    arrays["logits"][1, 1] = np.nan


def _arrays(**changes):
    def f(rows, arrays):
        for k, fn in changes.items():
            arrays[k] = fn(arrays[k])
    return f


def _empty(rows, arrays):
    rows.clear()
    for k in arrays:
        arrays[k] = arrays[k][:0]


EXTRA_CLT = team("C-K-BANA-01_CLT_1", "team_final", "Banana", "FXC-a", "known", cond="CLT")
PARITY = [
    # name, bad_input (dict of build kwargs; "records" may be a function of RECORDS), bad_file, validator check
    ("split pilot", {"records": _swap(1, c1.ImageRecord("val/x.jpg", "gsd", "pilot", "Banana"))},
     _rows(row=1, split="pilot"), "C1.split_allowed"),
    ("source/split mismatch", {"records": _swap(1, c1.ImageRecord("val/x.jpg", "gsd", "team_dev", "Banana"))},
     _rows(row=1, split="team_dev"), "C1.source_split"),
    ("source neither gsd nor team", {"records": _swap(1, c1.ImageRecord("val/x.jpg", "camera", "gsd_val", "Banana"))},
     _rows(row=1, source="camera"), "C1.source_split"),
    ("empty true_label", {"records": _swap(1, c1.ImageRecord("val/x.jpg", "gsd", "gsd_val", ""))},
     _rows(row=1, true_label=""), "C1.required_field"),
    ("empty image_id", {"records": _swap(1, c1.ImageRecord("", "gsd", "gsd_val", "Banana"))},
     _rows(row=1, image_id=""), "C1.required_field"),
    ("team row missing condition", {"records": _swap(4, team("C-K-BANA-01_PLN_1", "team_dev", "Banana", "FXC-a", "known", cond=""))},
     _rows(row=4, condition=""), "C1.required_field"),
    ("GSD row with a team field", {"records": _swap(1, c1.ImageRecord("val/x.jpg", "gsd", "gsd_val", "Banana", physical_item_id="C-K-BANA-09"))},
     _rows(row=1, physical_item_id="C-K-BANA-09"), "C1.required_field"),
    ("empty preprocess_id", {"preprocess_id": ""}, _rows(row=0, preprocess_id=""), "C1.required_field"),
    ("bad label_kind_at_collection", {"records": _swap(4, team("C-K-BANA-01_PLN_1", "team_dev", "Banana", "FXC-a", "Known"))},
     _rows(row=4, label_kind_at_collection="Known"), "C1.label_kind"),
    ("condition not configured", {"records": _swap(4, team("C-K-BANA-01_XYZ_1", "team_dev", "Banana", "FXC-a", "known", cond="XYZ"))},
     _rows(row=4, condition="XYZ", image_id="C-K-BANA-01_XYZ_1"), "C1.condition"),
    ("bad physical_item_id", {"records": _swap(4, team("BANANA_PLN_1", "team_dev", "Banana", "FXC-a", "known", item="BANANA"))},
     _rows(row=4, physical_item_id="BANANA", image_id="BANANA_PLN_1"), "C1.item_naming"),
    ("bad team image_id", {"records": _swap(4, team("C-K-BANA-01_PLN_1.jpg", "team_dev", "Banana", "FXC-a", "known", item="C-K-BANA-01"))},
     _rows(row=4, image_id="C-K-BANA-01_PLN_1.jpg"), "C1.item_naming"),
    ("K item with UNF label", {"records": _swap(5, team("C-K-ZZAA-01_PLN_1", "team_final", "UNF:ZZAA", "FXC-a", "unfamiliar"))},
     _rows(row=5, physical_item_id="C-K-ZZAA-01", image_id="C-K-ZZAA-01_PLN_1"), "C1.item_kind_label"),
    ("U item without UNF label", {"records": _swap(4, team("C-U-BANA-01_PLN_1", "team_dev", "Banana", "FXC-a", "known"))},
     _rows(row=4, physical_item_id="C-U-BANA-01", image_id="C-U-BANA-01_PLN_1"), "C1.item_kind_label"),
    ("unfamiliar code not configured", {"records": _swap(5, team("C-U-ZZAA-01_PLN_1", "team_final", "UNF:QQQQ", "FXC-a", "unfamiliar"))},
     _rows(row=5, true_label="UNF:QQQQ"), "C1.true_label"),
    ("duplicate image_id", {"records": lambda recs: recs + [recs[0]], "extra_rows": 1},
     lambda rows, arrays: rows.append(dict(rows[0])), "C1.key_unique"),
    ("gsd_test image in training set", {"training_image_ids": TRAINING | {RECORDS[2].image_id}},
     _rows(row=2, in_classifier_training="true"), "C1.gsd_test_leakage"),
    ("physical item in both team splits", {"records": lambda recs: recs + [EXTRA_CLT], "extra_rows": 1},
     _extra({"image_id": "C-K-BANA-01_CLT_1", "condition": "CLT", "split": "team_final"}), "C1.item_split_separation"),
    ("same list, different kind", {"records": _swap(4, team("C-K-BANA-01_PLN_1", "team_dev", "Banana", "FXC-a", "unfamiliar"))},
     _rows(row=4, label_kind_at_collection="unfamiliar"), "C1.provenance_same_list"),
    ("different list, kind change, no approval", {"records": _swap(4, team("C-K-BANA-01_PLN_1", "team_dev", "Banana", "FXC-b", "unfamiliar"))},
     _rows(row=4, category_list_id_at_collection="FXC-b", label_kind_at_collection="unfamiliar"), "C1.provenance_review_gate"),
    ("logits width", {"logits": "narrow"}, _arrays(logits=lambda a: a[:, :2]), "C1.logits_width"),
    ("NaN logits", {"logits": "nan"}, _nan, "C1.top1_softmax"),
    ("features without columns", {"features": "empty"}, _arrays(features=lambda a: a[:, :0]), "C1.npz_structure"),
    ("bad checkpoint_sha256", {"checkpoint_sha256": "abc"}, _all_rows(checkpoint_sha256="abc"), "C1.value_format"),
    ("negative fold", {"fold": -1}, _all_rows(fold="-1"), "C1.value_format"),
    ("unknown category list", {"category_list_id": "NOPE"}, _all_rows(category_list_id="NOPE"), "C1.unknown_category_list"),
    ("no rows", {"records": lambda recs: [], "rows": 0}, _empty, "C1.no_rows"),
]
# Run-level rules, checked by write_predictions against the run it writes into.
RUN_PARITY = [
    ("inference_run_id differs from the run", {"inference_run_id": "inf-20261202-090000-0bad"},
     _all_rows(inference_run_id="inf-20261202-090000-0bad"), "C1.manifest_match"),
    ("classifier_run_id differs from the run", {"classifier_run_id": "clf-20261130-120000-0bad"},
     _all_rows(classifier_run_id="clf-20261130-120000-0bad"), "C1.manifest_match"),
    ("checkpoint not recorded as a run input", {"no_checkpoint_input": True}, None, "C1.checkpoint_manifest"),
]


class ValidatorParityTest(_Base):

    def bad_build_kwargs(self, spec, rid):
        kw, n = dict(spec), len(RECORDS)
        records = kw.pop("records", None)
        rows = kw.pop("rows", None)
        extra = kw.pop("extra_rows", 0)
        kw.pop("no_checkpoint_input", None)
        if records is not None:
            kw["records"] = records(list(RECORDS))
        m = (n + extra) if rows is None else rows
        logits = np.vstack([self.logits] + [self.logits[4:5]] * extra)[:m]
        features = np.vstack([self.features] + [self.features[4:5]] * extra)[:m]
        if kw.get("logits") == "narrow":
            logits = logits[:, :2]
        elif kw.get("logits") == "nan":
            logits = logits.copy()
            logits[1, 1] = np.nan
        if kw.get("features") == "empty":
            features = features[:, :0]
        kw["logits"], kw["features"] = logits, features
        kw.setdefault("inference_run_id", rid)
        return kw

    def validator_checks(self, bad_file, rand, checkpoint_input=True):
        """Write a valid output, apply bad_file to it by hand (bypassing the writer) and run validate_c1."""
        rid = f"inf-20261202-090000-{rand:04x}"
        good = self.build(inference_run_id=rid)
        rows = [dict(r) for r in good.rows]
        arrays = {k: v.copy() for k, v in good.arrays.items()}
        if bad_file:
            bad_file(rows, arrays)
        with self.start_run(rand=rand) as run:
            if checkpoint_input:
                run.add_input(f"outputs/classifier/{CLF}/model.bin")
            c1.cm.write_csv(run.dir / "predictions.csv", c1.COLUMNS, rows)
            c1.cm.save_npz(run.dir / "arrays.npz", **arrays)
        code, out = self.validate("validate_c1.py", run.dir, "--config-root", self.repo)
        return code, set(re.findall(r"ERROR \[(C1\.[a-z_0-9]+)\]", out)), out

    def test_every_row_and_array_rule_is_enforced_by_both(self):
        for i, (name, bad_input, bad_file, check) in enumerate(PARITY):
            with self.subTest(name):
                rid = f"inf-20261202-090000-{0x1000 + i:04x}"
                with self.assertRaises(c1.Contract1Error, msg=f"writer accepted: {name}"):
                    self.build(**self.bad_build_kwargs(bad_input, rid))
                code, checks, out = self.validator_checks(bad_file, 0x2000 + i)
                self.assertEqual(code, 1, f"validator accepted: {name}\n{out}")
                self.assertIn(check, checks, out)

    def test_every_run_level_rule_is_enforced_by_both(self):
        for i, (name, bad_input, bad_file, check) in enumerate(RUN_PARITY):
            with self.subTest(name):
                rand = 0x3000 + i
                kw = self.bad_build_kwargs(bad_input, f"inf-20261202-090000-{rand:04x}")
                preds = self.build(**kw)
                with self.assertRaises(ValueError, msg=f"writer accepted: {name}"):
                    with self.start_run(rand=rand) as run:
                        if not bad_input.get("no_checkpoint_input"):
                            run.add_input(f"outputs/classifier/{CLF}/model.bin")
                        c1.write_predictions(run, preds)
                self.assertFalse((run.dir / "predictions.csv").exists())
                code, checks, out = self.validator_checks(bad_file, 0x4000 + i,
                                                          checkpoint_input=not bad_input.get("no_checkpoint_input"))
                self.assertEqual(code, 1, f"validator accepted: {name}\n{out}")
                self.assertIn(check, checks, out)

    def test_the_unmodified_file_passes_the_validator(self):
        code, checks, out = self.validator_checks(None, 0x5000)
        self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
