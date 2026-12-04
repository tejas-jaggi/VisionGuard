"""Tests for A2 configuration and provenance (src/classifier/config.py, provenance.py). No PyTorch needed.

Synthetic GSD-shaped data and temporary folders only; a stub replaces Git."""
import copy
import datetime as dt
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
import classifier_fixtures as fx                        # noqa: E402
from classifier import provenance as prov               # noqa: E402
from classifier.config import ConfigError, load_config, validate_config   # noqa: E402
from foundation import run_manifest as rm               # noqa: E402

NOW = lambda: dt.datetime(2026, 12, 3, 10, 0, 0, tzinfo=dt.timezone.utc)
GIT = lambda root: ("0123456789abcdef0123456789abcdef01234567", False)


class ConfigTest(unittest.TestCase):

    def refused(self, pattern, cfg):
        with self.assertRaisesRegex(ConfigError, pattern):
            validate_config(cfg)

    def test_complete_config_is_accepted(self):
        validate_config(fx.config())
        validate_config(fx.config(selection=None))

    def test_provisional_values_have_no_defaults(self):
        for key, pattern in (("preprocess", "config.preprocess is required"), ("model", "config.model is required"),
                             ("selection", "config.selection is required")):
            self.refused(pattern, fx.config(**{key: fx.DROP}))
        self.refused("training.fold is required", fx.config(training={"splits": ["gsd_train"]}))
        m = fx.config()["model"]
        del m["fine_tune"]
        self.refused("model.fine_tune is required", fx.config(model=m))
        p = dict(fx.config()["preprocess"], preprocess_id="")
        self.refused("PV-8", fx.config(preprocess=p))

    def test_gsd_test_team_and_pilot_splits_are_refused(self):
        for splits in (["gsd_test"], ["gsd_train", "gsd_test"], ["team_dev"], ["pilot"]):
            self.refused("never|not a GroceryStoreDataset split", fx.config(training={"splits": splits, "fold": None}))
        sel = dict(fx.config()["selection"], splits=["gsd_test"])
        self.refused("never", fx.config(selection=sel))

    def test_selection_must_not_overlap_training(self):
        sel = dict(fx.config()["selection"], splits=["gsd_train"])
        self.refused("must not overlap", fx.config(selection=sel))

    def test_selection_rule_and_purpose_must_agree(self):
        sel = dict(fx.config()["selection"], checkpoint_rule="last_epoch")
        self.refused("goes with purpose checkpoint_selection", fx.config(selection=sel))
        sel = dict(fx.config()["selection"], purposes=["checkpoint_selection", "early_stopping"])
        self.refused("early_stopping_patience is required", fx.config(selection=sel))
        sel["early_stopping_patience"] = 0
        self.refused("positive integer", fx.config(selection=sel))

    def test_unknown_settings_and_bad_values_are_refused(self):
        self.refused("lr_schedule is not a known setting", dict(fx.config(), lr_schedule="cosine"))
        self.refused("epochs must be an integer", fx.config(epochs=True))
        self.refused("absolute", fx.config(dataset={"gsd_path": "C:/data/gsd.zip"}))
        m = dict(fx.config()["model"], initial_weights={"source": "torchvision"})
        self.refused("initial_weights", fx.config(model=m))
        self.refused("preprocess.crop", fx.config(preprocess=fx.preprocess(crop={"center": 64})))
        self.refused("fold.train_folds", fx.config(training={"splits": ["gsd_train"],
                                                             "fold": {"fold_file": "folds.csv", "train_folds": []}}))

    def test_non_finite_numbers_and_unhashable_elements_are_config_errors(self):
        self.refused("optimizer.lr", fx.config(optimizer=dict(fx.config()["optimizer"], lr=float("inf"))))
        self.refused("weight_decay", fx.config(optimizer=dict(fx.config()["optimizer"], weight_decay=float("nan"))))
        self.refused("train_augment", fx.config(preprocess=dict(fx.config()["preprocess"], train_augment=[["hflip"]])))
        self.refused("purposes", fx.config(selection=dict(fx.config()["selection"], purposes=[["x"]])))

    def test_integers_too_large_for_a_float_are_config_errors(self):
        self.refused("optimizer.lr", fx.config(optimizer=dict(fx.config()["optimizer"], lr=10 ** 400)))

    def test_preprocess_block_must_spell_out_every_operation(self):
        """Audit item B: no torchvision default decides model input; every setting is written in the config."""
        P = fx.preprocess
        for key in ("exif_transpose", "resize", "crop", "normalize", "train_augment"):
            with self.subTest(missing=key):
                self.refused(f"preprocess.{key} is required", fx.config(preprocess=P(**{key: fx.DROP})))
        cases = [("old shorthand resize", P(resize=256), "preprocess.resize"),
                 ("old shorthand normalize", P(normalize="imagenet"), "preprocess.normalize"),
                 ("missing interpolation", P(resize={"shorter_side": 32}), "interpolation is required"),
                 ("unknown interpolation", P(resize={"shorter_side": 32, "interpolation": "lanczos"}), "interpolation"),
                 ("antialias is not a setting", P(resize={"shorter_side": 32, "interpolation": "bilinear", "antialias": False}),
                  "antialias is not a known setting"),
                 ("resize too large", P(resize={"shorter_side": 4097, "interpolation": "bilinear"}, crop={"center": 224}),
                  "shorter_side"),
                 ("zero crop", P(crop={"center": 0}), "preprocess.crop"),
                 ("random crop", P(crop={"random": 32}), "preprocess.crop"),
                 ("exif as string", P(exif_transpose="yes"), "exif_transpose"),
                 ("two means", P(normalize={"mean": [0.5, 0.5], "std": [0.2, 0.2, 0.2]}), "normalize"),
                 ("zero std", P(normalize={"mean": [0.5] * 3, "std": [0.2, 0.0, 0.2]}), "normalize"),
                 ("NaN mean", P(normalize={"mean": [float("nan")] * 3, "std": [0.2] * 3}), "normalize"),
                 ("mean outside 0-1", P(normalize={"mean": [1.5] * 3, "std": [0.2] * 3}), "normalize"),
                 ("bare augment name", P(train_augment=["hflip"]), "train_augment"),
                 ("flip without p", P(train_augment=[{"op": "hflip"}]), "train_augment"),
                 ("flip p of 0", P(train_augment=[{"op": "hflip", "p": 0}]), "train_augment"),
                 ("flip p above 1", P(train_augment=[{"op": "hflip", "p": 1.5}]), "train_augment"),
                 ("unknown op", P(train_augment=[{"op": "vflip", "p": 0.5}]), "train_augment"),
                 ("op twice", P(train_augment=[{"op": "hflip", "p": 0.5}] * 2), "train_augment")]
        for name, pre, pattern in cases:
            with self.subTest(name):
                self.refused(pattern, fx.config(preprocess=pre))
        validate_config(fx.config(batch_size=1, preprocess=P(normalize=None, exif_transpose=True,
                                                             train_augment=[{"op": "hflip", "p": 0.5}],
                                                             resize={"shorter_side": 1024, "interpolation": "bicubic"},
                                                             crop={"center": 1024})))

    def with_early_stopping(self, patience):
        return fx.config(selection={"splits": ["gsd_val"], "purposes": ["early_stopping"], "checkpoint_rule": "last_epoch",
                                    "early_stopping_patience": patience})

    def test_integer_settings_are_bounded(self):
        """Audit item C and the operational bounds (classifier.config): values that a library cannot take, that
        cannot do what they say, or that are far beyond what the project hardware can run fail validation."""
        fold = lambda k: fx.config(training={"splits": ["gsd_train"], "fold": {"fold_file": "f.csv", "train_folds": [k]}})
        side = lambda n, batch=1: fx.config(batch_size=batch, preprocess=fx.preprocess(
            resize={"shorter_side": n, "interpolation": "bilinear"}, crop={"center": min(n, 224)}))
        cases = [("seed above numpy's 2**32 - 1", fx.config(seed=2 ** 32), "seed"),
                 ("negative seed", fx.config(seed=-1), "seed"),
                 ("zero epochs", fx.config(epochs=0), "epochs"),
                 ("epochs beyond the operational cap", fx.config(epochs=301), "epochs"),
                 ("epochs beyond a C int", fx.config(epochs=2 ** 31), "epochs"),
                 ("zero batch size", fx.config(batch_size=0), "batch_size"),
                 ("batch size beyond the operational cap", fx.config(batch_size=257), "batch_size"),
                 ("batch size beyond a C int", fx.config(batch_size=2 ** 63), "batch_size"),
                 ("negative workers", fx.config(num_workers=-1), "num_workers"),
                 ("more workers than the cap", fx.config(num_workers=9), "num_workers"),
                 ("hundreds of workers", fx.config(num_workers=320), "num_workers"),
                 ("resize beyond the side cap", side(1025), "shorter_side"),
                 ("fold number beyond the cap", fold(100), "train_folds"),
                 ("fold number beyond a C int", fold(2 ** 31), "train_folds"),
                 ("patience that can never trigger", self.with_early_stopping(2), "early_stopping_patience"),
                 # epoch 1 always improves, so the earliest stop is after epoch patience + 1 = 2, the last epoch anyway
                 ("patience whose stop could only land on the last epoch", self.with_early_stopping(1),
                  "early_stopping_patience")]
        for name, cfg, pattern in cases:
            with self.subTest(name):
                self.refused(pattern, cfg)

    def test_batch_pixel_budget_bounds_batch_size_times_crop_area(self):
        """batch_size x crop.center^2 may not exceed 64 x 224^2 pixels (estimated activation memory, see config)."""
        crop = lambda c, batch: fx.config(batch_size=batch, preprocess=fx.preprocess(
            resize={"shorter_side": c, "interpolation": "bilinear"}, crop={"center": c}))
        validate_config(crop(224, 64))
        validate_config(crop(112, 256))
        self.refused("batch_size x crop", crop(224, 65))
        self.refused("batch_size x crop", crop(1024, 4))

    def test_upper_bounds_are_inclusive(self):
        validate_config(fx.config(seed=2 ** 32 - 1, epochs=300, batch_size=256, num_workers=8))
        validate_config(fx.config(training={"splits": ["gsd_train"], "fold": {"fold_file": "f.csv", "train_folds": [99]}}))
        validate_config(dict(self.with_early_stopping(1), epochs=3))

    def test_booleans_are_never_accepted_as_integers(self):
        for key in ("epochs", "batch_size", "seed", "num_workers"):
            with self.subTest(key):
                self.refused(key, fx.config(**{key: True}))
        self.refused("train_folds", fx.config(training={"splits": ["gsd_train"],
                                                        "fold": {"fold_file": "f.csv", "train_folds": [False]}}))
        self.refused("early_stopping_patience", self.with_early_stopping(True))

    def test_malformed_nested_types_are_config_errors(self):
        for key, value in (("dataset", []), ("training", "gsd_train"), ("selection", "gsd_val"), ("model", 5),
                           ("preprocess", []), ("optimizer", None), ("epochs", "10"), ("device", ["cpu"]),
                           ("deterministic", "true")):
            with self.subTest(key):
                self.refused(key, fx.config(**{key: value}))
        self.refused("training.fold", fx.config(training={"splits": ["gsd_train"], "fold": "folds.csv"}))
        self.refused("initial_weights", fx.config(model=dict(fx.config()["model"], initial_weights="none")))
        self.refused("must be an object", ["not", "a", "config"])

    def test_duplicate_keys_in_the_config_file_are_refused(self):
        """json.loads keeps the last duplicate silently, so the hashed bytes would say two different things."""
        with tempfile.TemporaryDirectory() as tmp:
            rel = fx.write_config(tmp, fx.config())
            path = Path(tmp) / rel
            text = path.read_text(encoding="utf-8")
            for name, changed in (("top level", text.replace('"epochs": 2,', '"epochs": 2,\n  "epochs": 900,')),
                                  ("nested", text.replace('"lr": 0.01,', '"lr": 0.01,\n    "lr": 5.0,'))):
                path.write_text(changed, encoding="utf-8")
                with self.subTest(name), self.assertRaisesRegex(ConfigError, "more than once"):
                    load_config(tmp, rel)

    def test_deeply_nested_config_file_is_a_config_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel = fx.write_config(tmp, fx.config())
            (Path(tmp) / rel).write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "nested too deeply"):
                load_config(tmp, rel)

    def test_config_path_must_be_under_configs_classifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ConfigError, "configs/classifier"):
                load_config(tmp, "configs/other/x.json")


class PlanTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.repo, self.data = fx.make_roots(self._tmp.name, real_images=False)

    def tearDown(self):
        self._tmp.cleanup()

    def plan(self, **changes):
        return prov.plan_training(validate_config(fx.config(**changes)), self.data, self.repo)

    def test_training_and_selection_membership_follow_the_index_order(self):
        p = self.plan()
        want_train = [l.split(",")[0] for l in fx.index_lines("train") if "Arla" not in l]
        want_sel = [l.split(",")[0] for l in fx.index_lines("val") if "Arla" not in l]
        self.assertEqual([i.image_id for i in p.training_images], want_train)
        self.assertEqual([i.image_id for i in p.selection_images], want_sel)
        self.assertTrue(all(i.split == "gsd_train" for i in p.training_images))
        self.assertFalse({i.image_id for i in p.training_images + p.selection_images if i.image_id.startswith("test/")})

    def test_category_hash_is_the_hash_of_the_list_file_bytes(self):
        data = (self.repo / "configs/categories/FXA-a.csv").read_bytes()
        p = self.plan()
        self.assertEqual(p.category.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(p.category.names, ("Golden-Delicious", "Banana", "Kiwi"))

    def test_no_selection_block_means_no_selection_images(self):
        self.assertEqual(self.plan(selection=None).selection_images, ())

    def test_fold_subset_uses_only_the_requested_folds(self):
        ids = [l.split(",")[0] for l in fx.index_lines("train") if "Arla" not in l]
        rows = "".join(f"{i},{k % 3}\n" for k, i in enumerate(ids))
        (self.data / "folds.csv").write_bytes(("image_id,fold\n" + rows).encode("utf-8"))
        p = self.plan(training={"splits": ["gsd_train"], "fold": {"fold_file": "folds.csv", "train_folds": [0, 2]}})
        self.assertEqual([i.image_id for i in p.training_images], [i for k, i in enumerate(ids) if k % 3 in (0, 2)])
        self.assertEqual(p.fold_file_sha256, hashlib.sha256((self.data / "folds.csv").read_bytes()).hexdigest())

    def test_requested_fold_missing_from_the_fold_file_is_refused(self):
        ids = [l.split(",")[0] for l in fx.index_lines("train") if "Arla" not in l]
        (self.data / "folds.csv").write_bytes(("image_id,fold\n" + "".join(f"{i},{k % 3}\n" for k, i in enumerate(ids))).encode())
        with self.assertRaisesRegex(prov.ProvenanceError, "fold 30"):
            self.plan(training={"splits": ["gsd_train"], "fold": {"fold_file": "folds.csv", "train_folds": [0, 30]}})

    def test_training_dataset_must_be_the_zip_file_not_a_folder(self):
        folder = self.data / "datasets" / "extracted"
        import zipfile
        with zipfile.ZipFile(self.data / fx.GSD_REL) as z:
            z.extractall(folder)
        with self.assertRaisesRegex(prov.ProvenanceError, "must be the dataset ZIP file"):
            self.plan(dataset={"gsd_path": "datasets/extracted"})

    def test_fold_file_naming_a_test_image_is_refused(self):
        (self.data / "folds.csv").write_bytes(b"image_id,fold\ntest/Fruit/Kiwi/Kiwi_001.jpg,0\n")
        with self.assertRaisesRegex(prov.ProvenanceError, "not eligible"):
            self.plan(training={"splits": ["gsd_train"], "fold": {"fold_file": "folds.csv", "train_folds": [0]}})

    def test_bad_fold_files_are_refused(self):
        for text, pattern in ((b"id,fold\nx,0\n", "columns"), (b"image_id,fold\nx,-1\n", "non-negative"),
                              (b"image_id,fold\nx,0\nx,1\n", "more than once")):
            (self.data / "folds.csv").write_bytes(text)
            with self.subTest(pattern), self.assertRaisesRegex(prov.ProvenanceError, pattern):
                self.plan(training={"splits": ["gsd_train"], "fold": {"fold_file": "folds.csv", "train_folds": [0]}})

    def fold_plan(self, rows, train_folds=(0,)):
        (self.data / "folds.csv").write_bytes(("image_id,fold\n" + rows).encode("utf-8"))
        return self.plan(training={"splits": ["gsd_train"],
                                   "fold": {"fold_file": "folds.csv", "train_folds": list(train_folds)}})

    def eligible_rows(self, n_folds=2):
        ids = [l.split(",")[0] for l in fx.index_lines("train") if "Arla" not in l]
        return "".join(f"{i},{k % n_folds}\n" for k, i in enumerate(ids))

    def test_rows_in_unselected_folds_must_also_be_valid(self):
        """A bad assignment is refused even when its fold is not trained on in this run (audit item A)."""
        for name, row in (("gsd_test image", "test/Fruit/Kiwi/Kiwi_001.jpg"),
                          ("team photo", "C-K-BANA-01_PLN_1"),
                          ("unknown id", "nonsense"),
                          ("out-of-list training image", "train/Packages/Milk/Arla-Standard-Milk/Arla-Standard-Milk_001.jpg"),
                          ("image of a split not trained on", "val/Fruit/Banana/Banana_001.jpg")):
            with self.subTest(name), self.assertRaisesRegex(prov.ProvenanceError, "not eligible training images"):
                self.fold_plan(self.eligible_rows() + f"{row},1\n", train_folds=[0])

    def test_fold_file_must_assign_every_eligible_training_image(self):
        rows = self.eligible_rows().splitlines(keepends=True)
        with self.assertRaisesRegex(prov.ProvenanceError, "does not assign 1 eligible training image"):
            self.fold_plan("".join(rows[:-1]))

    def test_fold_numbers_must_be_plain_decimal_integers(self):
        good = self.eligible_rows()
        for bad in ("١", "01", "+1", " 1", "1.0", "100", str(2 ** 31)):
            with self.subTest(bad), self.assertRaisesRegex(prov.ProvenanceError, "fold"):
                self.fold_plan(good.replace(",1\n", f",{bad}\n", 1))

    def test_valid_fold_file_with_selected_and_unselected_folds_is_accepted(self):
        p = self.fold_plan(self.eligible_rows(n_folds=3), train_folds=[1])
        ids = [l.split(",")[0] for l in fx.index_lines("train") if "Arla" not in l]
        self.assertEqual([i.image_id for i in p.training_images], [i for k, i in enumerate(ids) if k % 3 == 1])

    def test_training_set_record_has_exactly_the_implemented_keys(self):
        p = self.plan()
        rec = prov.training_set_record(p, "clf-20261203-100000-0001")
        self.assertEqual(set(rec), {"splits", "category_list_id", "category_list_sha256", "image_list", "image_count",
                                    "selection_set"})
        self.assertEqual(rec["image_list"], {"path": "outputs/classifier/clf-20261203-100000-0001/training_images.csv",
                                             "sha256": hashlib.sha256(prov.image_list_bytes(p.training_images)).hexdigest()})
        self.assertEqual(rec["image_count"], 12)
        self.assertEqual(set(rec["selection_set"]), {"splits", "purposes", "image_list", "image_count"})
        plain = prov.training_set_record(self.plan(selection=None), "clf-20261203-100000-0001")
        self.assertEqual(set(plain), {"splits", "category_list_id", "category_list_sha256", "image_list", "image_count"})
        self.assertNotIn(None, plain.values())

    def test_image_list_columns_and_order(self):
        p = self.plan()
        lines = prov.image_list_bytes(p.training_images).decode("utf-8").splitlines()
        self.assertEqual(lines[0], "image_id,split,class_name")
        self.assertEqual(lines[1], "train/Fruit/Apple/Golden-Delicious/Golden-Delicious_001.jpg,gsd_train,Golden-Delicious")


class LoadClassifierRunTest(unittest.TestCase):
    """load_classifier_run, the inference side of the training provenance, on hand-made runs (no PyTorch)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.repo, self.data = fx.make_roots(self._tmp.name, real_images=False)
        self.cfg_rel = fx.write_config(self.repo, fx.config())

    def tearDown(self):
        self._tmp.cleanup()

    def make_run(self, rand=1, status="ok", tamper=None, cfg=None, record_fold_input=True):
        cfg = cfg or fx.config()
        p = prov.plan_training(validate_config(cfg), self.data, self.repo)
        run_id = rm.new_run_id("classifier", NOW, lambda: rand)
        record = prov.training_set_record(p, run_id)
        if tamper:
            tamper(record)
        run = rm.Run.start("classifier", self.cfg_rel, repo_root=self.repo, data_root=self.data, seeds={}, device="cpu",
                           git_info=GIT, now=NOW, rand=lambda: rand, run_id=run_id, category_list_id=fx.LIST_ID,
                           training_set=record)
        if cfg["training"]["fold"] is not None and record_fold_input:
            run.add_input(cfg["training"]["fold"]["fold_file"])
        (run.dir / prov.TRAINING_LIST).write_bytes(prov.image_list_bytes(p.training_images))
        run.add_output(prov.TRAINING_LIST)
        (run.dir / prov.SELECTION_LIST).write_bytes(prov.image_list_bytes(p.selection_images))
        run.add_output(prov.SELECTION_LIST)
        (run.dir / prov.CHECKPOINT).write_bytes(b"synthetic checkpoint")
        run.add_output(prov.CHECKPOINT)
        run.finish(status)
        return run, p

    def test_verified_run_returns_the_exact_training_list_and_checkpoint(self):
        run, p = self.make_run()
        got = prov.load_classifier_run(self.data, run.run_id, self.repo)
        self.assertEqual(got.training_image_ids, tuple(i.image_id for i in p.training_images))
        self.assertEqual(got.checkpoint_path, f"outputs/classifier/{run.run_id}/checkpoint.pt")
        self.assertEqual(got.checkpoint_sha256, hashlib.sha256(b"synthetic checkpoint").hexdigest())
        self.assertEqual(got.category_names, ("Golden-Delicious", "Banana", "Kiwi"))

    def test_failed_run_is_refused(self):
        run, _ = self.make_run(status="failed")
        with self.assertRaisesRegex(prov.ProvenanceError, "status 'failed'"):
            prov.load_classifier_run(self.data, run.run_id, self.repo)

    def test_changed_training_list_or_checkpoint_is_refused(self):
        for rand, name in ((2, prov.TRAINING_LIST), (3, prov.CHECKPOINT)):
            run, _ = self.make_run(rand=rand)
            (run.dir / name).write_bytes(b"changed\n")
            with self.subTest(name), self.assertRaisesRegex(prov.ProvenanceError, "no longer matches"):
                prov.load_classifier_run(self.data, run.run_id, self.repo)

    def test_category_file_changed_since_training_is_refused(self):
        run, _ = self.make_run()
        (self.repo / "configs/categories/FXA-a.csv").write_bytes(b"class_name,gsd_class_id\nKiwi,7\nBanana,6\n")
        with self.assertRaisesRegex(prov.ProvenanceError, "has changed since"):
            prov.load_classifier_run(self.data, run.run_id, self.repo)

    def test_inconsistent_records_are_refused(self):
        cases = [(lambda r: r.update(image_count=99), "image_count"),
                 (lambda r: r.update(splits=["gsd_test"]), "must be a list from"),
                 (lambda r: r["image_list"].update(sha256="0" * 64), "not a run output with the same sha256"),
                 (lambda r: r.update(extra="x"), "must have exactly"),
                 (lambda r: r.update(category_list_id="K37-draft"), "differs from the manifest")]
        for rand, (tamper, pattern) in enumerate(cases, start=10):
            run, _ = self.make_run(rand=rand, tamper=tamper)
            with self.subTest(pattern), self.assertRaisesRegex(prov.ProvenanceError, pattern):
                prov.load_classifier_run(self.data, run.run_id, self.repo)

    def test_malformed_selection_records_are_refused(self):
        cases = [(lambda r: r["selection_set"].update(splits=["gsd_test"]), "selection_set.splits"),
                 (lambda r: r.update(selection_set=["not", "an", "object"]), "selection_set must"),
                 (lambda r: r.update(splits=5), "splits")]
        for rand, (tamper, pattern) in enumerate(cases, start=20):
            run, _ = self.make_run(rand=rand, tamper=tamper)
            with self.subTest(pattern), self.assertRaisesRegex(prov.ProvenanceError, pattern):
                prov.load_classifier_run(self.data, run.run_id, self.repo)

    def test_malformed_folds_and_purposes_are_refused(self):
        cases = [(lambda r: r.update(folds=None), "folds"),
                 (lambda r: r.update(folds={"fold_file": {"path": "f.csv", "sha256": "0" * 64}, "train_folds": "0"}), "folds"),
                 (lambda r: r["selection_set"].update(purposes=7), "purposes")]
        for rand, (tamper, pattern) in enumerate(cases, start=30):
            run, _ = self.make_run(rand=rand, tamper=tamper)
            with self.subTest(pattern), self.assertRaisesRegex(prov.ProvenanceError, pattern):
                prov.load_classifier_run(self.data, run.run_id, self.repo)

    def test_corrupt_manifest_or_missing_checkpoint_is_a_provenance_error(self):
        run, _ = self.make_run(rand=40)
        (run.dir / prov.CHECKPOINT).unlink()
        with self.assertRaises(prov.ProvenanceError):
            prov.load_classifier_run(self.data, run.run_id, self.repo)
        for rand, change in ((41, {"outputs": 5}), (42, {"outputs": [{"path": ["a"], "sha256": "0" * 64}]})):
            run, _ = self.make_run(rand=rand)
            path = run.dir / "run_manifest.json"
            m = json.loads(path.read_text(encoding="utf-8"))
            m.update(change)
            path.write_text(json.dumps(m), encoding="utf-8")
            with self.subTest(change), self.assertRaises(prov.ProvenanceError):
                prov.load_classifier_run(self.data, run.run_id, self.repo)

    def test_plan_records_the_dataset_zip_hash(self):
        p = prov.plan_training(validate_config(fx.config()), self.data, self.repo)
        self.assertEqual(p.gsd_sha256, hashlib.sha256((self.data / fx.GSD_REL).read_bytes()).hexdigest())

    def test_selection_images_never_count_as_training_images(self):
        run, p = self.make_run()
        got = prov.load_classifier_run(self.data, run.run_id, self.repo)
        self.assertFalse(set(got.training_image_ids) & {i.image_id for i in p.selection_images})

    def test_verified_run_exposes_the_selection_images_and_folds(self):
        """Review finding: inference must be able to tell which images chose the checkpoint, and the folds used."""
        run, p = self.make_run(rand=50)
        got = prov.load_classifier_run(self.data, run.run_id, self.repo)
        self.assertEqual(got.selection_image_ids, tuple(i.image_id for i in p.selection_images))
        self.assertIsNone(got.train_folds)
        ids = [l.split(",")[0] for l in fx.index_lines("train") if "Arla" not in l]
        (self.data / "folds.csv").write_bytes(("image_id,fold\n" + "".join(f"{i},{k % 2}\n" for k, i in enumerate(ids))).encode())
        cfg = fx.config(training={"splits": ["gsd_train"], "fold": {"fold_file": "folds.csv", "train_folds": [1]}},
                        selection=None)
        run, p = self.make_run(rand=51, cfg=cfg)
        got = prov.load_classifier_run(self.data, run.run_id, self.repo)
        self.assertEqual((got.train_folds, got.selection_image_ids), ((1,), ()))

    def test_fold_file_must_be_a_run_input_with_the_recorded_hash(self):
        ids = [l.split(",")[0] for l in fx.index_lines("train") if "Arla" not in l]
        (self.data / "folds.csv").write_bytes(("image_id,fold\n" + "".join(f"{i},{k % 2}\n" for k, i in enumerate(ids))).encode())
        cfg = fx.config(training={"splits": ["gsd_train"], "fold": {"fold_file": "folds.csv", "train_folds": [0]}})
        run, _ = self.make_run(rand=52, cfg=cfg, record_fold_input=False)
        with self.assertRaisesRegex(prov.ProvenanceError, "fold file"):
            prov.load_classifier_run(self.data, run.run_id, self.repo)


class PreprocessIdTest(unittest.TestCase):
    """preprocess_id reuse check over existing classifier runs (synthetic manifests only)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def manifest(self, name, body):
        d = self.root / "outputs" / "classifier" / name
        d.mkdir(parents=True)
        (d / "run_manifest.json").write_bytes(body if isinstance(body, bytes) else json.dumps(body).encode("utf-8"))

    def test_only_ok_runs_with_the_same_id_and_another_spec_conflict(self):
        pre = fx.preprocess()
        self.assertEqual(prov.preprocess_id_conflicts(self.root, pre), [])          # no outputs folder yet
        self.manifest("clf-20261203-100000-0001", {"status": "ok", "config": {"preprocess": fx.preprocess()}})
        self.manifest("clf-20261203-100000-0002", {"status": "failed", "config": {"preprocess": fx.preprocess(exif_transpose=True)}})
        self.manifest("clf-20261203-100000-0003", {"status": "ok", "config": {"preprocess": fx.preprocess(
            exif_transpose=True, preprocess_id="other-v1")}})
        (self.root / "outputs" / "classifier" / "clf-20261203-100000-0004").mkdir()   # in progress: no manifest
        self.assertEqual(prov.preprocess_id_conflicts(self.root, pre), [])
        self.manifest("clf-20261203-100000-0005", {"status": "ok", "config": {"preprocess": fx.preprocess(exif_transpose=True)}})
        self.assertEqual(prov.preprocess_id_conflicts(self.root, pre), ["clf-20261203-100000-0005"])

    def test_malformed_manifests_never_crash_and_unreadable_ones_are_errors(self):
        self.manifest("clf-20261203-100000-0001", [1, 2])
        self.manifest("clf-20261203-100000-0002", {"status": "ok", "config": "not an object"})
        self.assertEqual(prov.preprocess_id_conflicts(self.root, fx.preprocess()), [])
        self.manifest("clf-20261203-100000-0003", b"{not json")
        with self.assertRaisesRegex(prov.ProvenanceError, "cannot read .*preprocess_id"):
            prov.preprocess_id_conflicts(self.root, fx.preprocess())


if __name__ == "__main__":
    unittest.main()
