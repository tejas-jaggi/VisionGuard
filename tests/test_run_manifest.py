"""Tests for the contract-4 run-manifest helper (src/foundation/run_manifest.py).

Every test uses temporary folders for both the repository root and VG_DATA_ROOT, and a stub instead
of Git, so nothing is written to the real repository and no Git command runs."""
import datetime as dt
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from foundation import run_manifest as rm            # noqa: E402

NOW = lambda: dt.datetime(2026, 12, 1, 13, 0, 0, tzinfo=dt.timezone.utc)
GIT = lambda root: ("0123456789abcdef0123456789abcdef01234567", False)
INF_ID = "inf-20261201-110000-a001"


class RunManifestTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.repo, self.data = base / "repo", base / "data"
        (self.repo / "configs" / "reliability").mkdir(parents=True)
        self.data.mkdir()
        self.cfg_rel = "configs/reliability/fx.json"
        (self.repo / self.cfg_rel).write_bytes(b'{"method": "lr", "seed": 0}\n')
        (self.data / "outputs" / "inference" / INF_ID).mkdir(parents=True)
        (self.data / "outputs" / "inference" / INF_ID / "predictions.csv").write_bytes(b"synthetic\n")

    def tearDown(self):
        self._tmp.cleanup()

    def start(self, stage="reliability", run_id=None, **fields):
        if stage == "reliability" and not fields:
            fields = dict(scored_inference_run_id=INF_ID, training_inference_run_ids=[], upstream_run_ids=[INF_ID])
        return rm.Run.start(stage, self.cfg_rel, repo_root=self.repo, data_root=self.data, seeds={"numpy": 0},
                            device="cpu", git_info=GIT, now=NOW, rand=lambda: 0x00ff, run_id=run_id, **fields)

    def validate_cli(self, manifest):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "validators" / "validate_c4.py"), str(manifest),
                            "--data-root", str(self.data)], capture_output=True, text=True)
        return p.returncode, p.stdout

    def test_new_run_id_uses_stage_code_utc_time_and_4_hex(self):
        self.assertEqual(rm.new_run_id("evaluation", now=NOW, rand=lambda: 0x00ff), "eval-20261201-130000-00ff")

    def test_successful_run_writes_a_valid_write_once_manifest(self):
        with self.start() as run:
            (run.dir / "reliability_scores.csv").write_bytes(b"synthetic scores\n")
            run.add_output("reliability_scores.csv")
            run.add_input(f"outputs/inference/{INF_ID}/predictions.csv")
        path = self.data / "outputs" / "reliability" / "rel-20261201-130000-00ff" / "run_manifest.json"
        m = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "ok")
        self.assertEqual(m["config"], {"method": "lr", "seed": 0})
        self.assertEqual(m["config_sha256"], hashlib.sha256((self.repo / self.cfg_rel).read_bytes()).hexdigest())
        self.assertEqual(m["outputs"][0]["path"], "outputs/reliability/rel-20261201-130000-00ff/reliability_scores.csv")
        self.assertEqual(m["inputs"][0]["path"], f"outputs/inference/{INF_ID}/predictions.csv")
        self.assertNotIn(b"\r", path.read_bytes())
        self.assertEqual(self.validate_cli(path)[0], 0)

    def test_unknown_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            self.start(stage="training")

    def test_run_id_that_does_not_match_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            self.start(run_id="inf-20261201-130000-00ff")
        self.assertFalse((self.data / "outputs" / "reliability").exists())

    def test_missing_stage_fields_are_rejected_before_any_folder_is_created(self):
        with self.assertRaisesRegex(ValueError, "scored_inference_run_id"):
            self.start(training_inference_run_ids=[], upstream_run_ids=[INF_ID])
        self.assertFalse((self.data / "outputs" / "reliability").exists())

    def test_existing_run_folder_is_never_overwritten(self):
        with self.start() as run:
            pass
        manifest = run.dir / "run_manifest.json"
        before = manifest.read_bytes()
        with self.assertRaises(FileExistsError):
            self.start()
        self.assertEqual(manifest.read_bytes(), before)

    def test_finish_never_overwrites_a_run_manifest_already_in_the_run_folder(self):
        run = self.start()
        path = run.dir / "run_manifest.json"
        path.write_bytes(b"written by the stage script\n")
        with self.assertRaises(FileExistsError):
            run.finish()
        self.assertEqual(path.read_bytes(), b"written by the stage script\n")

    def test_failed_run_records_failed_status_and_reraises(self):
        with self.assertRaises(RuntimeError):
            with self.start() as run:
                raise RuntimeError("training crashed")
        m = json.loads((run.dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "failed")

    def test_tampered_output_is_detected_by_the_validator(self):
        with self.start() as run:
            (run.dir / "reliability_scores.csv").write_bytes(b"synthetic scores\n")
            run.add_output("reliability_scores.csv")
        (run.dir / "reliability_scores.csv").write_bytes(b"tampered\n")
        code, out = self.validate_cli(run.dir / "run_manifest.json")
        self.assertEqual(code, 1)
        self.assertIn("C4.output_sha256", out)

    def test_data_root_inside_the_repository_is_refused(self):
        with self.assertRaisesRegex(ValueError, "inside the repository"):
            rm.Run.start("evaluation", self.cfg_rel, repo_root=self.repo, data_root=self.repo / "data", seeds={},
                         device="cpu", git_info=GIT, now=NOW, rand=lambda: 1, upstream_run_ids=[INF_ID])

    def test_config_must_be_a_json_file_under_configs(self):
        (self.repo / "loose.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            rm.Run.start("evaluation", "loose.json", repo_root=self.repo, data_root=self.data, seeds={},
                         device="cpu", git_info=GIT, now=NOW, rand=lambda: 1, upstream_run_ids=[INF_ID])

    def test_absolute_or_missing_paths_are_rejected(self):
        with self.start() as run:
            with self.assertRaises(ValueError):
                run.add_input("C:/Users/someone/x.csv")
            with self.assertRaises(ValueError):
                run.add_output("../escape.csv")
            with self.assertRaises(FileNotFoundError):
                run.add_output("not_written.csv")

    def test_git_unavailable_marks_the_run_dirty(self):
        def no_git(root):
            raise FileNotFoundError("git")
        run = rm.Run.start("evaluation", self.cfg_rel, repo_root=self.repo, data_root=self.data, seeds={},
                           device="cpu", git_info=no_git, now=NOW, rand=lambda: 2, upstream_run_ids=[INF_ID])
        run.finish()
        m = json.loads((run.dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["git_commit"], m["git_dirty"]), ("none", True))


if __name__ == "__main__":
    unittest.main()
