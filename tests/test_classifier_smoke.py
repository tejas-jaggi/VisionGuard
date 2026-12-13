"""A4: CPU smoke test for the classifier (model, training run, checkpoint, inference hand-off). Needs PyTorch.

Small and deterministic: 32x32 synthetic JPEGs in a GSD-shaped ZIP, CPU only, two epochs, a stub instead of Git,
and temporary folders for both the config root and VG_DATA_ROOT. No real dataset, photo or downloaded weight is
used, and nothing is written into the repository. Skipped (and reported as skipped) where PyTorch is absent."""
import datetime as dt
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None

if HAVE_TORCH:
    import torch                                        # noqa: E402
    import torchvision                                  # noqa: E402

    import classifier_fixtures as fx                    # noqa: E402
    from classifier import contract1 as c1              # noqa: E402
    from classifier import model as cmodel              # noqa: E402
    from classifier import provenance as prov           # noqa: E402
    from classifier import train                        # noqa: E402
    from classifier.config import ConfigError           # noqa: E402
    from classifier.gsd import GSDSource, load_classes, load_split   # noqa: E402
    from foundation import run_manifest as rm           # noqa: E402

NOW = lambda: dt.datetime(2026, 12, 3, 11, 0, 0, tzinfo=dt.timezone.utc)
GIT = lambda root: ("0123456789abcdef0123456789abcdef01234567", False)


def repo_snapshot():
    return sorted((p.relative_to(REPO).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in REPO.rglob("*") if p.is_file() and not {".git", ".venv"} & set(p.relative_to(REPO).parts))


@unittest.skipUnless(HAVE_TORCH, "PyTorch/torchvision not installed; A4 CPU smoke test not run")
class ModelSmokeTest(unittest.TestCase):

    def test_forward_loss_backward_and_optimizer_step(self):
        torch.manual_seed(0)
        model = cmodel.build_model(3, "full")
        x, y = torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 2, 1])
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (4, 3))
        loss = torch.nn.functional.cross_entropy(logits, y)
        self.assertTrue(torch.isfinite(loss))
        before = model.fc.weight.detach().clone()
        loss.backward()
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        self.assertFalse(torch.equal(before, model.fc.weight.detach()))

    def test_fine_tune_depth_controls_which_parameters_train(self):
        trainable = lambda m: {n.split(".")[0] for n, p in m.named_parameters() if p.requires_grad}
        self.assertEqual(trainable(cmodel.build_model(3, "head_only")), {"fc"})
        self.assertEqual(trainable(cmodel.build_model(3, "last_block")), {"layer4", "fc"})
        self.assertIn("conv1", trainable(cmodel.build_model(3, "full")))

    def test_logits_and_features_match_the_model_and_contract_widths(self):
        model = cmodel.build_model(5, "full").eval()
        x = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            logits, feats = cmodel.logits_and_features(model, x)
            self.assertTrue(torch.allclose(logits, model(x), atol=1e-6))
        self.assertEqual((tuple(logits.shape), tuple(feats.shape)), ((2, 5), (2, cmodel.FEATURE_DIM)))

    def test_frozen_layers_keep_their_batchnorm_statistics(self):
        torch.manual_seed(0)
        for fine_tune, frozen_changes in (("head_only", False), ("last_block", False), ("full", True)):
            model = cmodel.build_model(3, fine_tune)
            cmodel.set_train_mode(model, fine_tune)
            before = model.bn1.running_mean.clone()
            model(torch.randn(4, 3, 32, 32) * 3 + 1)
            with self.subTest(fine_tune):
                self.assertEqual(not torch.equal(before, model.bn1.running_mean), frozen_changes)
                self.assertEqual(model.fc.training, True)

    def test_initial_weights_are_loaded_strictly_from_a_state_dict(self):
        src = cmodel.build_model(1000, "full").state_dict()
        model = cmodel.build_model(3, "full", initial_state_dict=src)
        self.assertTrue(torch.equal(model.conv1.weight, src["conv1.weight"]))
        with self.assertRaises(RuntimeError):
            cmodel.build_model(3, "full", initial_state_dict={"bad": torch.zeros(1)})

    def test_checkpoint_round_trip_is_write_once_and_keeps_category_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = cmodel.build_model(3, "full").eval()
            meta = {"category_names": ["Kiwi", "Banana", "Golden-Delicious"], "fine_tune": "full"}
            path = Path(tmp) / "checkpoint.pt"
            cmodel.save_checkpoint(path, model, meta)
            with self.assertRaises(FileExistsError):
                cmodel.save_checkpoint(path, model, meta)
            loaded, got = cmodel.load_checkpoint(path)
            x = torch.randn(2, 3, 32, 32)
            with torch.no_grad():
                self.assertTrue(torch.equal(model(x), loaded(x)))
            self.assertEqual(got["category_names"], ["Kiwi", "Banana", "Golden-Delicious"])


def _image(w, h, orientation=None):
    """A non-square synthetic JPEG with distinct pixels, optionally carrying an EXIF orientation tag."""
    import numpy as np
    from PIL import Image
    arr = np.random.default_rng(w * 1000 + h).integers(0, 256, (h, w, 3), dtype=np.uint8)
    buf, img = io.BytesIO(), Image.fromarray(arr)
    kw = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kw["exif"] = exif.tobytes()
    img.save(buf, format="JPEG", quality=95, **kw)
    return buf.getvalue()


def _by_hand(jpeg, pre, flip):
    """The preprocess block applied step by step with Pillow and numpy only (independent of torchvision)."""
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(jpeg)) as im:
        im = ImageOps.exif_transpose(im) if pre["exif_transpose"] else im
        im = im.convert("RGB")
        w, h = im.size
        s = pre["resize"]["shorter_side"]
        size = (s, int(s * h / w)) if w <= h else (int(s * w / h), s)
        method = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}
        im = im.resize(size, method[pre["resize"]["interpolation"]])
    c = pre["crop"]["center"]
    top, left = int(round((size[1] - c) / 2.0)), int(round((size[0] - c) / 2.0))
    a = np.asarray(im, dtype=np.float32)[top:top + c, left:left + c] / 255.0
    if flip:
        a = a[:, ::-1]
    if pre["normalize"] is not None:
        a = (a - np.array(pre["normalize"]["mean"], np.float32)) / np.array(pre["normalize"]["std"], np.float32)
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def _apply(transform, jpeg):
    from PIL import Image
    with Image.open(io.BytesIO(jpeg)) as im:
        return transform(im)


@unittest.skipUnless(HAVE_TORCH, "PyTorch/torchvision not installed; preprocessing test not run")
class PreprocessTest(unittest.TestCase):
    """Audit item B: the transform does exactly what the preprocess block says, and nothing implicit."""

    def test_transform_follows_every_setting_of_the_preprocess_block(self):
        jpeg = _image(50, 37)
        for interp in ("nearest", "bilinear", "bicubic"):
            pre = fx.preprocess(resize={"shorter_side": 20, "interpolation": interp}, crop={"center": 16},
                                normalize={"mean": [0.4, 0.5, 0.6], "std": [0.2, 0.25, 0.3]},
                                train_augment=[{"op": "hflip", "p": 1.0}])
            with self.subTest(interp):
                self.assertTrue(torch.allclose(_apply(train.make_transform(pre, train=True), jpeg),
                                               _by_hand(jpeg, pre, flip=True), atol=1e-6))
                self.assertTrue(torch.allclose(_apply(train.make_transform(pre, train=False), jpeg),
                                               _by_hand(jpeg, pre, flip=False), atol=1e-6))
        raw = fx.preprocess(normalize=None, resize={"shorter_side": 20, "interpolation": "bilinear"}, crop={"center": 16})
        out = _apply(train.make_transform(raw, train=False), jpeg)
        self.assertEqual((out.dtype, tuple(out.shape)), (torch.float32, (3, 16, 16)))
        self.assertTrue(0.0 <= float(out.min()) and float(out.max()) <= 1.0)

    def test_exif_orientation_is_applied_only_when_configured(self):
        jpeg = _image(40, 24, orientation=6)                # stored landscape, displayed portrait
        outs = {}
        for exif in (True, False):
            pre = fx.preprocess(exif_transpose=exif, resize={"shorter_side": 20, "interpolation": "bilinear"},
                                crop={"center": 16})
            outs[exif] = _apply(train.make_transform(pre, train=False), jpeg)
            with self.subTest(exif=exif):
                self.assertTrue(torch.allclose(outs[exif], _by_hand(jpeg, pre, flip=False), atol=1e-6))
        self.assertFalse(torch.allclose(outs[True], outs[False]))

    def test_malformed_preprocess_spec_is_refused_by_make_transform(self):
        for pre in ({"preprocess_id": "x", "resize": 32, "crop": 32, "normalize": "imagenet", "train_augment": []},
                    fx.preprocess(train_augment=[{"op": "hflip", "p": 2}])):
            with self.assertRaisesRegex(ValueError, "preprocess"):
                train.make_transform(pre, train=False)


@unittest.skipUnless(HAVE_TORCH, "PyTorch/torchvision not installed; DataLoader worker test not run")
class WorkerLoadingTest(unittest.TestCase):
    """Audit item D: num_workers > 0 under the platform's start method (spawn on Windows), synthetic ZIP only."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo, self.data = fx.make_roots(self._tmp.name)
        self.before = repo_snapshot()

    def zip_is_released(self):
        """On Windows an open file cannot be renamed, so a successful rename shows no process still holds the ZIP.
        Elsewhere (POSIX allows renaming open files) the check proves nothing, so it is skipped there."""
        if sys.platform != "win32":
            self.skipTest("the ZIP-release check relies on Windows file locking")
        z = self.data / fx.GSD_REL
        moved = z.with_name("moved.zip")
        os.replace(z, moved)
        os.replace(moved, z)
        return True

    def test_workers_load_the_same_images_and_labels_in_the_same_order(self):
        import multiprocessing
        if sys.platform == "win32":
            self.assertEqual(multiprocessing.get_start_method(), "spawn")
        names = [n for n, _ in fx.LIST_ROWS]
        with GSDSource(self.data / fx.GSD_REL) as src:
            classes = load_classes(src)
            images = [i for i in load_split(src, "gsd_train", classes) if i.class_name in names]
        transform = train.make_transform(fx.preprocess(), train=False)
        out = {}
        for workers in (0, 2):
            ds = train.GSDImageDataset(self.data / fx.GSD_REL, images, names, transform)
            loader = torch.utils.data.DataLoader(ds, batch_size=5, shuffle=False, num_workers=workers)
            batches = list(loader)
            out[workers] = (torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches]))
            if workers:
                self.assertIsNone(ds._src)              # the main process never opened the ZIP; each worker did
            ds.close()
            del loader
        self.assertTrue(torch.equal(out[0][0], out[2][0]))
        self.assertEqual(out[2][1].tolist(), [names.index(i.class_name) for i in images])
        self.assertTrue(self.zip_is_released())

    def test_training_with_workers_is_ok_repeatable_and_releases_the_zip(self):
        cfg = fx.config(num_workers=2, selection=None, preprocess=fx.preprocess(train_augment=[{"op": "hflip", "p": 0.5}]))
        cfg_rel = fx.write_config(self.repo, cfg)
        dirs = [train.run_training(cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW,
                                   rand=lambda r=r: r) for r in (0x1401, 0x1402)]
        for d in dirs:
            self.assertEqual(json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))["status"], "ok")
        a, b = (torch.load(d / prov.CHECKPOINT, weights_only=True)["state_dict"] for d in dirs)
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertEqual(repo_snapshot(), self.before)
        self.assertTrue(self.zip_is_released())             # last: skipped on non-Windows platforms


@unittest.skipUnless(HAVE_TORCH, "PyTorch/torchvision not installed; A2 end-to-end training test not run")
class TrainingRunTest(unittest.TestCase):
    """End-to-end clf runs on synthetic data, then the A3 hand-off, all on CPU."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.repo, cls.data = fx.make_roots(cls._tmp.name, real_images=True)
        cls.cfg_rel = fx.write_config(cls.repo, fx.config())
        cls.before = repo_snapshot()
        cls.run_dir = train.run_training(cls.cfg_rel, data_root=cls.data, repo_root=cls.repo, git_info=GIT, now=NOW,
                                         rand=lambda: 0x0a01)
        cls.manifest = json.loads((cls.run_dir / "run_manifest.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_manifest_is_ok_and_passes_the_contract_4_validator(self):
        self.assertEqual(self.manifest["status"], "ok")
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "validators" / "validate_c4.py"),
                            str(self.run_dir / "run_manifest.json"), "--data-root", str(self.data)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(self.manifest["seeds"], {"python": 0, "numpy": 0, "torch": 0})
        self.assertEqual(self.manifest["config"], fx.config())
        self.assertIn("torch", self.manifest["versions"])

    def test_training_set_records_the_exact_list_and_both_hashes_agree(self):
        ts, outputs = self.manifest["training_set"], {e["path"]: e["sha256"] for e in self.manifest["outputs"]}
        self.assertEqual(set(ts), {"splits", "category_list_id", "category_list_sha256", "image_list", "image_count",
                                   "selection_set"})
        data = (self.data / ts["image_list"]["path"]).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), ts["image_list"]["sha256"])
        self.assertEqual(outputs[ts["image_list"]["path"]], ts["image_list"]["sha256"])
        ids = [line.split(",")[0] for line in data.decode("utf-8").splitlines()[1:]]
        want = [line.split(",")[0] for line in fx.index_lines("train") if "Arla" not in line]
        self.assertEqual(ids, want)
        self.assertEqual(ts["image_count"], len(want))
        self.assertEqual(ts["category_list_sha256"],
                         hashlib.sha256((self.repo / "configs/categories/FXA-a.csv").read_bytes()).hexdigest())

    def test_selection_set_is_separate_hashed_and_never_training(self):
        sel = self.manifest["training_set"]["selection_set"]
        outputs = {e["path"]: e["sha256"] for e in self.manifest["outputs"]}
        self.assertEqual((sel["splits"], sel["purposes"]), (["gsd_val"], ["checkpoint_selection"]))
        self.assertEqual(outputs[sel["image_list"]["path"]], sel["image_list"]["sha256"])
        sel_ids = {l.split(",")[0] for l in (self.data / sel["image_list"]["path"]).read_text(encoding="utf-8").splitlines()[1:]}
        self.assertTrue(sel_ids and all(i.startswith("val/") for i in sel_ids))
        train_ids = set(prov.load_classifier_run(self.data, self.manifest["run_id"], self.repo).training_image_ids)
        self.assertFalse(sel_ids & train_ids)

    def test_no_gsd_test_image_is_used_anywhere(self):
        for name in (prov.TRAINING_LIST, prov.SELECTION_LIST):
            self.assertNotIn("test/", (self.run_dir / name).read_text(encoding="utf-8"))

    def test_checkpoint_is_a_hashed_output_and_reloads_with_the_list_order(self):
        outputs = {e["path"]: e["sha256"] for e in self.manifest["outputs"]}
        ckpt = self.run_dir / prov.CHECKPOINT
        self.assertEqual(outputs[f"outputs/classifier/{self.manifest['run_id']}/checkpoint.pt"],
                         hashlib.sha256(ckpt.read_bytes()).hexdigest())
        model, meta = cmodel.load_checkpoint(ckpt)
        self.assertEqual(meta["category_names"], ["Golden-Delicious", "Banana", "Kiwi"])
        self.assertEqual(meta["classifier_run_id"], self.manifest["run_id"])
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(2, 3, 32, 32)).shape), (2, 3))

    def test_checkpoint_keeps_the_full_preprocess_spec_and_rebuilds_the_inference_transform(self):
        model, meta = cmodel.load_checkpoint(self.run_dir / prov.CHECKPOINT)
        self.assertEqual(meta["preprocess"], fx.config()["preprocess"])
        self.assertEqual(meta["preprocess_schema"], train.PREPROCESS_SCHEMA)
        self.assertEqual({meta["torchvision"], meta["pillow"]} - {None, ""}, {meta["torchvision"], meta["pillow"]})
        jpeg = _image(45, 33, orientation=3)
        self.assertTrue(torch.equal(_apply(train.inference_transform(meta), jpeg),
                                    _apply(train.make_transform(fx.config()["preprocess"], train=False), jpeg)))
        with self.assertRaisesRegex(ValueError, "preprocess_schema"):
            train.inference_transform(dict(meta, preprocess_schema="vg-preprocess-0"))

    def test_same_seed_gives_identical_weights(self):
        other = train.run_training(self.cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW,
                                   rand=lambda: 0x0a02)
        a = torch.load(self.run_dir / prov.CHECKPOINT, weights_only=True)["state_dict"]
        b = torch.load(other / prov.CHECKPOINT, weights_only=True)["state_dict"]
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_existing_run_folder_and_checkpoint_are_never_overwritten(self):
        ckpt = self.run_dir / prov.CHECKPOINT
        before = ckpt.read_bytes()
        with self.assertRaises(FileExistsError):
            train.run_training(self.cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW,
                               rand=lambda: 0x0a01)
        self.assertEqual(ckpt.read_bytes(), before)

    def test_failure_during_training_is_recorded_as_a_failed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, data = fx.make_roots(tmp, real_images=False)      # placeholder bytes: images cannot be decoded
            cfg_rel = fx.write_config(repo, fx.config())
            with self.assertRaises(Exception):
                train.run_training(cfg_rel, data_root=data, repo_root=repo, git_info=GIT, now=NOW, rand=lambda: 0x0b01)
            run_dir = next((data / "outputs" / "classifier").iterdir())
            m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["status"], "failed")
            self.assertFalse((run_dir / prov.CHECKPOINT).exists())
            with self.assertRaisesRegex(prov.ProvenanceError, "status 'failed'"):
                prov.load_classifier_run(data, m["run_id"], repo)

    def test_cuda_config_without_a_usable_device_is_refused_before_any_run_folder(self):
        cfg_rel = fx.write_config(self.repo, fx.config(device="cuda"), name="cuda.json")
        with mock.patch.object(train.torch.cuda, "is_available", return_value=False), \
                self.assertRaisesRegex(RuntimeError, "no usable CUDA"):
            train.run_training(cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW, rand=lambda: 0x0c01)
        self.assertFalse((self.data / "outputs" / "classifier" / "clf-20261203-110000-0c01").exists())

    def test_inference_can_use_the_checkpoint_and_training_list_to_write_contract_1(self):
        clf = prov.load_classifier_run(self.data, self.manifest["run_id"], self.repo)
        model, meta = cmodel.load_checkpoint(self.data / clf.checkpoint_path)
        with GSDSource(self.data / fx.GSD_REL) as src:
            classes = load_classes(src)
            images = load_split(src, "gsd_test", classes)[:3] + load_split(src, "gsd_train", classes)[:1]
        dataset = train.GSDImageDataset(self.data / fx.GSD_REL, images, list(clf.category_names),
                                        train.make_transform(meta["preprocess"], train=False))
        x = torch.stack([dataset[i][0] for i in range(len(images))])
        with torch.no_grad():
            logits, feats = cmodel.logits_and_features(model, x)
        inf_id = "inf-20261203-110000-0d01"
        preds = c1.build_predictions([c1.ImageRecord.from_gsd(i) for i in images], logits.numpy(), feats.numpy(),
                                     category_list_id=clf.category_list_id, config_root=self.repo,
                                     inference_run_id=inf_id, classifier_run_id=clf.run_id,
                                     checkpoint_sha256=clf.checkpoint_sha256, preprocess_id=meta["preprocess"]["preprocess_id"],
                                     training_image_ids=clf.training_image_ids,
                                     category_list_sha256=clf.category_list_sha256)
        self.assertEqual([r["in_classifier_training"] for r in preds.rows], ["false", "false", "false", "true"])
        cfg_rel = fx.write_config(self.repo, {"note": "synthetic inference config"}, name="inference.json")
        with rm.Run.start("inference", cfg_rel, repo_root=self.repo, data_root=self.data, seeds={}, device="cpu",
                          git_info=GIT, now=NOW, rand=lambda: 0x0d01, category_list_id=clf.category_list_id,
                          classifier_run_id=clf.run_id, upstream_run_ids=[clf.run_id]) as run:
            run.add_input(clf.checkpoint_path)
            run.add_input(clf.training_list_path)
            c1.write_predictions(run, preds)
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "validators" / "validate_c1.py"), str(run.dir),
                            "--config-root", str(self.repo)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout)

    def test_global_torch_state_is_restored_after_a_run(self):
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = True, False
        torch.manual_seed(123)
        rng_before = torch.get_rng_state()
        try:
            train.run_training(self.cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW,
                               rand=lambda: 0x0e01)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
            self.assertEqual((torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic), (True, False))
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        finally:
            torch.use_deterministic_algorithms(False)
            torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = False

    def test_config_changed_after_validation_fails_the_run(self):
        real_plan = train.prov.plan_training
        cfg_rel = fx.write_config(self.repo, fx.config(), name="changing.json")

        def plan_then_edit(cfg, data_root, config_root):
            plan = real_plan(cfg, data_root, config_root)
            fx.write_config(self.repo, fx.config(epochs=7), name="changing.json")
            return plan
        with mock.patch.object(train.prov, "plan_training", plan_then_edit), \
                self.assertRaisesRegex(RuntimeError, "changed after it was validated"):
            train.run_training(cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW, rand=lambda: 0x0f01)
        m = json.loads((self.data / "outputs/classifier/clf-20261203-110000-0f01/run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "failed")

    def test_dataset_zip_changed_after_planning_fails_the_run(self):
        real_plan = train.prov.plan_training
        appended = []

        def plan_then_change_zip(cfg, data_root, config_root):
            plan = real_plan(cfg, data_root, config_root)
            with open(self.data / fx.GSD_REL, "ab") as fh:     # append bytes: the ZIP is no longer the planned one
                fh.write(b"\0")
            appended.append(True)
            return plan
        try:
            with mock.patch.object(train.prov, "plan_training", plan_then_change_zip), \
                    self.assertRaisesRegex(RuntimeError, "dataset .* changed after it was read"):
                train.run_training(self.cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW,
                                   rand=lambda: 0x1001)
            m = json.loads((self.data / "outputs/classifier/clf-20261203-110000-1001/run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["status"], "failed")
        finally:                                               # restore the ZIP for the other tests
            if appended:                                       # only if the byte was really appended
                data = (self.data / fx.GSD_REL).read_bytes()
                (self.data / fx.GSD_REL).write_bytes(data[:-1])

    def fresh_run(self, cfg, rand, prepare=None):
        """A run on its own synthetic roots; returns (exception or None, run folder or None, data root)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo, data = fx.make_roots(tmp.name)
        self.fresh_repo = repo
        if prepare:
            prepare(data)
        cfg_rel = fx.write_config(repo, cfg)
        try:
            train.run_training(cfg_rel, data_root=data, repo_root=repo, git_info=GIT, now=NOW, rand=lambda: rand)
            err = None
        except Exception as ex:                         # noqa: BLE001 - the test inspects it
            err = ex
        runs = list((data / "outputs" / "classifier").iterdir()) if (data / "outputs" / "classifier").exists() else []
        return err, (runs[0] if runs else None), data

    def test_non_finite_training_loss_fails_the_run_without_a_checkpoint(self):
        """Audit item G: a diverged run (loss NaN or infinity) must not be recorded as ok."""
        cfg = fx.config(optimizer={"name": "sgd", "lr": 1e30, "momentum": 0.0, "weight_decay": 0.0}, selection=None)
        err, run_dir, _ = self.fresh_run(cfg, 0x1101)
        self.assertIsInstance(err, RuntimeError)
        self.assertIn("non-finite", str(err))
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "failed")
        self.assertFalse((run_dir / prov.CHECKPOINT).exists())

    def test_dataset_changed_during_training_leaves_no_checkpoint(self):
        real_train = train._train

        def train_then_change_zip(run, cfg, plan, *args):
            result = real_train(run, cfg, plan, *args)
            with open(plan.gsd_path, "ab") as fh:
                fh.write(b"\0")
            return result
        with mock.patch.object(train, "_train", train_then_change_zip):
            err, run_dir, _ = self.fresh_run(fx.config(), 0x1201)
        self.assertRegex(str(err), "changed while the run was training")
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "failed")
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()),
                         ["run_manifest.json", prov.SELECTION_LIST, prov.TRAINING_LIST])

    def test_failure_writing_the_checkpoint_leaves_no_training_log(self):
        """Review finding: outputs are written together or not at all."""
        with mock.patch.object(train.cmodel, "write_checkpoint", side_effect=OSError("disk full (simulated)")):
            err, run_dir, _ = self.fresh_run(fx.config(), 0x1501)
        self.assertIsInstance(err, OSError)
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "failed")
        self.assertFalse((run_dir / "training_log.csv").exists())
        self.assertNotIn("training_log.csv", " ".join(e["path"] for e in m["outputs"]))
        self.assertFalse((run_dir / prov.CHECKPOINT).exists())

    def test_command_line_reports_config_problems_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            code = train.main(["--config", "configs/classifier/does-not-exist.json", "--data-root", tmp])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_command_line_shows_the_finalization_note_when_a_failed_run_also_fails_finalization(self):
        """Patch 1 attaches a finalization failure to the run's own exception as a note; train.main must print it."""
        import functools
        real = rm.check_manifest

        def failing_check(m, data_root, manifest_path=None):
            rep = real(m, data_root, manifest_path)
            if m.get("stage") == "classifier" and m.get("status") == "failed":    # the final check, not Run.start's
                rep.error("C4.simulated", "simulated final-check failure")
            return rep

        def crash(*args, **kwargs):
            raise RuntimeError("simulated training crash")
        with tempfile.TemporaryDirectory() as tmp:
            repo, data = fx.make_roots(tmp, real_images=True)
            cfg_rel = fx.write_config(repo, fx.config())
            stub = functools.partial(train.run_training, repo_root=repo, git_info=GIT, now=NOW, rand=lambda: 0x0c01)
            with mock.patch.object(train, "run_training", stub), mock.patch.object(rm, "check_manifest", failing_check), \
                    mock.patch.object(train, "_fit", crash), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                code = train.main(["--config", cfg_rel, "--data-root", str(data)])
        self.assertEqual(code, 1)
        self.assertIn("ERROR: RuntimeError: simulated training crash", err.getvalue())
        self.assertIn("NOTE: run manifest finalization also failed: ManifestError: [C4.simulated]", err.getvalue())

    def scripted_accuracy(self, accuracies, snapshots):
        """Replace the selection accuracy by a script, keeping a copy of the weights at each epoch's evaluation."""
        script = iter(accuracies)

        def fake(model, loader, device):
            snapshots.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return next(script)
        return mock.patch.object(train, "_accuracy", fake)

    def test_early_stopping_stops_after_patience_epochs_without_improvement(self):
        sel = {"splits": ["gsd_val"], "purposes": ["early_stopping", "checkpoint_selection"],
               "checkpoint_rule": "best_selection_accuracy", "early_stopping_patience": 1}
        snaps = []
        with self.scripted_accuracy([0.5, 0.4, 0.3, 0.2], snaps):
            err, run_dir, _ = self.fresh_run(fx.config(epochs=4, selection=sel), 0x1601)
        self.assertIsNone(err)
        _, meta = cmodel.load_checkpoint(run_dir / prov.CHECKPOINT)
        self.assertEqual((meta["epochs_run"], meta["selected_epoch"]), (2, 1))
        self.assertEqual(len((run_dir / "training_log.csv").read_text(encoding="utf-8").splitlines()), 1 + 2)
        sel_last = dict(sel, purposes=["early_stopping"], checkpoint_rule="last_epoch")
        with self.scripted_accuracy([0.5, 0.4, 0.3, 0.2], []):
            err, run_dir, _ = self.fresh_run(fx.config(epochs=4, selection=sel_last), 0x1602)
        _, meta = cmodel.load_checkpoint(run_dir / prov.CHECKPOINT)
        self.assertEqual((meta["epochs_run"], meta["selected_epoch"]), (2, 2))   # last epoch run, not the best

    def test_best_selection_accuracy_keeps_the_weights_of_the_best_epoch(self):
        snaps = []
        with self.scripted_accuracy([0.1, 0.9, 0.2], snaps):
            err, run_dir, _ = self.fresh_run(fx.config(epochs=3), 0x1701)
        self.assertIsNone(err)
        saved = torch.load(run_dir / prov.CHECKPOINT, weights_only=True)
        self.assertEqual(saved["meta"]["selected_epoch"], 2)
        same = lambda snap: all(torch.equal(saved["state_dict"][k], snap[k]) for k in snap)
        self.assertTrue(same(snaps[1]))
        self.assertFalse(same(snaps[2]))

    def test_fold_run_records_the_fold_file_and_trains_on_the_fold_subset_only(self):
        ids = [l.split(",")[0] for l in fx.index_lines("train") if "Arla" not in l]
        folds = ("image_id,fold\n" + "".join(f"{i},{k % 2}\n" for k, i in enumerate(ids))).encode("utf-8")
        cfg = fx.config(training={"splits": ["gsd_train"], "fold": {"fold_file": "folds/f2.csv", "train_folds": [0]}})

        def prepare(data):
            (data / "folds").mkdir()
            (data / "folds" / "f2.csv").write_bytes(folds)
        err, run_dir, data = self.fresh_run(cfg, 0x1801, prepare)
        self.assertIsNone(err)
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        sha = hashlib.sha256(folds).hexdigest()
        self.assertIn({"path": "folds/f2.csv", "sha256": sha}, m["inputs"])
        self.assertEqual(m["training_set"]["folds"], {"fold_file": {"path": "folds/f2.csv", "sha256": sha},
                                                      "train_folds": [0]})
        listed = [l.split(",")[0] for l in (run_dir / prov.TRAINING_LIST).read_text(encoding="utf-8").splitlines()[1:]]
        self.assertEqual(listed, ids[0::2])
        got = prov.load_classifier_run(data, m["run_id"], self.fresh_repo)
        self.assertEqual((got.train_folds, got.training_image_ids), ((0,), tuple(ids[0::2])))

    def test_global_state_is_restored_even_if_seeding_fails_part_way(self):
        import random
        random.seed(321)
        before = random.getstate()
        with mock.patch.object(train.np.random, "seed", side_effect=RuntimeError("seeding failed (simulated)")):
            err, run_dir, _ = self.fresh_run(fx.config(), 0x1901)
        self.assertIsInstance(err, RuntimeError)
        self.assertEqual(random.getstate(), before)

    def test_invalid_config_fails_before_any_run_folder(self):
        big = fx.preprocess(resize={"shorter_side": 224, "interpolation": "bilinear"}, crop={"center": 224})
        cases = ((0x1301, fx.config(seed=2 ** 32)), (0x1302, fx.config(batch_size=2 ** 63)),
                 (0x1303, fx.config(epochs=301)), (0x1304, fx.config(batch_size=257)),
                 (0x1305, fx.config(num_workers=9)), (0x1306, fx.config(batch_size=65, preprocess=big)))
        for rand, cfg in cases:
            err, run_dir, data = self.fresh_run(cfg, rand)
            with self.subTest(rand=rand):
                self.assertIsInstance(err, ConfigError)
                self.assertIsNone(run_dir)

    def test_preprocess_id_reused_with_a_different_spec_is_refused_before_any_run_folder(self):
        """Audit item D: contract 1 carries only preprocess_id, so one ID must never name two different specs."""
        changed = fx.config(preprocess=fx.preprocess(exif_transpose=True))          # same ID as the class-level run
        cfg_rel = fx.write_config(self.repo, changed, name="reused_id.json")
        with self.assertRaisesRegex(ConfigError, "synthetic-test-v1.*already used by classifier run"):
            train.run_training(cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW,
                               rand=lambda: 0x1501)
        self.assertFalse((self.data / "outputs/classifier/clf-20261203-110000-1501").exists())
        renamed = fx.config(preprocess=fx.preprocess(exif_transpose=True, preprocess_id="synthetic-test-exif-v1"))
        cfg_rel = fx.write_config(self.repo, renamed, name="new_id.json")
        run_dir = train.run_training(cfg_rel, data_root=self.data, repo_root=self.repo, git_info=GIT, now=NOW,
                                     rand=lambda: 0x1502)
        self.assertEqual(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["status"], "ok")

    def test_unusable_initial_weights_are_refused_before_any_run_folder(self):
        """Audit item D: a weights file that is not a ResNet-18 state dict of the expected shapes fails before the
        run folder exists (it used to fail inside the run, leaving a failed run folder)."""
        def writer(obj=None, raw=None):
            def prepare(data):
                (data / "weights").mkdir()
                if raw is not None:
                    (data / "weights" / "w.pt").write_bytes(raw)
                else:
                    torch.save(obj, data / "weights" / "w.pt")
            return prepare
        cases = {0x1401: writer(torchvision.models.resnet18(weights=None, num_classes=10).state_dict()),   # wrong fc
                 0x1402: writer({"conv1.weight": torch.zeros(1)}),                                         # missing keys
                 0x1403: writer(torch.zeros(3)),                                                           # not a dict
                 0x1404: writer(raw=b"not a torch file")}                                                  # corrupt
        cfg = fx.config(model={"architecture": "resnet18", "fine_tune": "full",
                               "initial_weights": {"source": "file", "path": "weights/w.pt"}})
        for rand, prepare in cases.items():
            err, run_dir, data = self.fresh_run(cfg, rand, prepare)
            with self.subTest(rand=hex(rand)):
                self.assertIsInstance(err, ConfigError)
                self.assertIn("model.initial_weights", str(err))
                self.assertIsNone(run_dir)
        good = writer(torchvision.models.resnet18(weights=None).state_dict())      # ImageNet-shaped, random values
        err, run_dir, _ = self.fresh_run(cfg, 0x1405, good)
        self.assertIsNone(err)
        self.assertEqual(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["status"], "ok")

    def test_nothing_was_written_into_the_repository(self):
        self.assertEqual(repo_snapshot(), self.before)


if __name__ == "__main__":
    unittest.main()
