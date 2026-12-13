"""Regression tests for run-manifest finalization (src/foundation/run_manifest.py: Run.finish / Run.__exit__).

Defects covered:
- A: when the final contract-4 check fails after outputs were recorded, the outputs stayed in the run folder;
- B: when the run body raised and finalization then raised ManifestError, the ManifestError replaced the
  original exception.
Synthetic files in temporary folders only; a stub replaces Git."""
import datetime as dt
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from foundation import run_manifest as rm            # noqa: E402

NOW = lambda: dt.datetime(2026, 12, 1, 13, 0, 0, tzinfo=dt.timezone.utc)
GIT = lambda root: ("0123456789abcdef0123456789abcdef01234567", False)
CLF_ID = "clf-20261201-100000-c001"
INF_ID = "inf-20261201-110000-a001"
REL_ID = "rel-20261201-120000-b001"
# The stage-specific fields each stage requires (contract 4), with valid synthetic values.
STAGE_FIELDS = {
    "classifier": dict(category_list_id="FX-a", training_set={"splits": ["gsd_train"]}),
    "inference": dict(category_list_id="FX-a", classifier_run_id=CLF_ID, upstream_run_ids=[CLF_ID]),
    "reliability": dict(scored_inference_run_id=INF_ID, training_inference_run_ids=[], upstream_run_ids=[INF_ID]),
    "evaluation": dict(upstream_run_ids=[REL_ID]),
    "collection_export": dict(category_list_id="FX-a"),
}
# A typical nested output layout per stage (evaluation figures and future report outputs are the nested case).
STAGE_OUTPUTS = {
    "classifier": ["checkpoint.pt", "training_log.csv"],
    "inference": ["predictions.csv", "arrays.npz"],
    "reliability": ["reliability_scores.csv", "models/lr.joblib"],
    "evaluation": ["metrics_selective.csv", "figures/risk_coverage.png", "figures/auroc/known.png", "report/tables/t1.csv"],
    "collection_export": ["team_images.csv", "reports/list_ids.txt"],
}


class _Base(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.repo, self.data = base / "repo", base / "data"
        (self.repo / "configs").mkdir(parents=True)
        self.data.mkdir()
        self.cfg_rel = "configs/fx.json"
        (self.repo / self.cfg_rel).write_bytes(b'{"seed": 0}\n')
        other = self.data / "outputs" / "inference" / INF_ID
        other.mkdir(parents=True)
        (other / "predictions.csv").write_bytes(b"another run's file\n")

    def tearDown(self):
        self._tmp.cleanup()

    def start(self, stage="reliability", rand=0x00ff, **override):
        fields = dict(STAGE_FIELDS[stage], **override)
        return rm.Run.start(stage, self.cfg_rel, repo_root=self.repo, data_root=self.data, seeds={"numpy": 0},
                            device="cpu", git_info=GIT, now=NOW, rand=lambda: rand, **fields)

    @staticmethod
    def put(run, name, data=b"synthetic\n"):
        """Write a file into the run folder (nested names create their folders) and record it as an output."""
        p = run.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        run.add_output(name)
        return p

    @staticmethod
    def manifest(run):
        return json.loads((run.dir / "run_manifest.json").read_text(encoding="utf-8"))

    @staticmethod
    def files(run):
        return sorted(p.relative_to(run.dir).as_posix() for p in run.dir.rglob("*"))

    def validate_c4(self, run):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "validators" / "validate_c4.py"),
                            str(run.dir / "run_manifest.json"), "--data-root", str(self.data)],
                           capture_output=True, text=True)
        return p.returncode, p.stdout


class FinalValidationFailureTest(_Base):
    """Defect A: a run whose final contract-4 check fails must not keep apparently usable outputs."""

    def test_validation_failure_after_outputs_were_written_removes_them(self):
        with self.assertRaises(rm.ManifestError):
            with self.start() as run:
                out = self.put(run, "reliability_scores.csv")
                out.write_bytes(b"changed after it was recorded\n")         # final C4 check: output_sha256
        self.assertEqual(self.files(run), ["run_manifest.json"])
        m = self.manifest(run)
        self.assertEqual((m["status"], m["outputs"]), ("failed", []))

    def test_validation_failure_from_a_stage_field_also_removes_the_outputs(self):
        """Run.start refuses a malformed stage field (T-A, tested in test_run_manifest.py); one that appears after a
        valid start (here written into run.base) is still caught by the final check, which removes the outputs."""
        with self.assertRaisesRegex(rm.ManifestError, "C4.field_type"):
            with self.start() as run:
                run.base["upstream_run_ids"] = ["not-a-run-id"]          # malformed after a valid start
                self.put(run, "reliability_scores.csv")
        self.assertEqual(self.files(run), ["run_manifest.json"])
        self.assertEqual(self.manifest(run)["status"], "failed")

    def test_every_one_of_several_outputs_is_removed(self):
        with self.assertRaises(rm.ManifestError):
            with self.start() as run:
                for name in ("a.csv", "b.csv", "c.csv"):
                    self.put(run, name)
                (run.dir / "b.csv").write_bytes(b"changed\n")
        self.assertEqual(self.files(run), ["run_manifest.json"])

    def test_nested_outputs_and_their_emptied_folders_are_removed(self):
        with self.assertRaises(rm.ManifestError):
            with self.start("evaluation") as run:
                for name in STAGE_OUTPUTS["evaluation"]:
                    self.put(run, name)
                (run.dir / "figures/auroc/known.png").write_bytes(b"changed\n")
        self.assertEqual(self.files(run), ["run_manifest.json"])

    def test_unrecorded_files_and_folders_with_other_content_are_left_alone(self):
        """Only recorded outputs are removed; a folder still holding an unrecorded file is not removed."""
        with self.assertRaises(rm.ManifestError):
            with self.start("evaluation") as run:
                self.put(run, "figures/a.png")
                (run.dir / "figures/notes.txt").write_bytes(b"not recorded\n")
                (run.dir / "figures/a.png").write_bytes(b"changed\n")
        self.assertEqual(self.files(run), ["figures", "figures/notes.txt", "run_manifest.json"])

    def test_finish_called_directly_cleans_up_too(self):
        run = self.start()
        self.put(run, "reliability_scores.csv").write_bytes(b"changed\n")
        with self.assertRaises(rm.ManifestError):
            run.finish()
        self.assertEqual(self.files(run), ["run_manifest.json"])

    def test_nothing_outside_the_run_folder_is_ever_deleted(self):
        """A forged output entry pointing at another run's file fails the check but that file survives."""
        victim = self.data / "outputs" / "inference" / INF_ID / "predictions.csv"
        with self.assertRaises(rm.ManifestError) as cm:
            with self.start() as run:
                self.put(run, "reliability_scores.csv")
                run.outputs.append({"path": f"outputs/inference/{INF_ID}/predictions.csv", "sha256": "0" * 64})
        self.assertEqual(victim.read_bytes(), b"another run's file\n")
        self.assertEqual(self.files(run), ["run_manifest.json"])
        self.assertIn("not inside this run's folder", str(cm.exception))
        self.assertEqual([o["path"] for o in self.manifest(run)["outputs"]], [f"outputs/inference/{INF_ID}/predictions.csv"])

    def test_cleanup_continues_after_one_file_cannot_be_deleted(self):
        real_unlink = pathlib.Path.unlink

        def unlink(self, *a, **kw):
            if self.name == "b.csv":
                raise PermissionError(13, "simulated lock", str(self))
            return real_unlink(self, *a, **kw)
        with mock.patch.object(pathlib.Path, "unlink", unlink):
            with self.assertRaises(rm.ManifestError) as cm:
                with self.start() as run:
                    for name in ("a.csv", "b.csv", "c.csv"):
                        self.put(run, name)
                    (run.dir / "a.csv").write_bytes(b"changed\n")
        self.assertEqual(self.files(run), ["b.csv", "run_manifest.json"])
        self.assertIn("b.csv", str(cm.exception))
        self.assertIn("simulated lock", str(cm.exception))
        # The manifest still lists the file that could not be removed (it does exist), and nothing else.
        self.assertEqual([o["path"].rsplit("/", 1)[-1] for o in self.manifest(run)["outputs"]], ["b.csv"])


class OriginalExceptionTest(_Base):
    """Defect B: the run body's exception must survive a finalization failure."""

    def test_original_exception_is_preserved_when_finalization_also_fails(self):
        with self.assertRaises(RuntimeError) as cm:
            with self.start() as run:
                run.base["upstream_run_ids"] = ["not-a-run-id"]          # malformed after a valid start
                self.put(run, "partial.csv")
                raise RuntimeError("training crashed")
        self.assertNotIsInstance(cm.exception, rm.ManifestError)
        self.assertEqual(str(cm.exception), "training crashed")
        notes = "\n".join(getattr(cm.exception, "__notes__", []))
        self.assertIn("ManifestError", notes)
        self.assertIn("C4.field_type", notes)
        self.assertEqual(self.files(run), ["run_manifest.json"])

    def test_cleanup_errors_do_not_replace_the_original_exception(self):
        real_unlink = pathlib.Path.unlink

        def unlink(self, *a, **kw):
            if self.name == "partial.csv":
                raise PermissionError(13, "simulated lock", str(self))
            return real_unlink(self, *a, **kw)
        with mock.patch.object(pathlib.Path, "unlink", unlink):
            with self.assertRaises(KeyError) as cm:
                with self.start() as run:
                    run.base["upstream_run_ids"] = ["not-a-run-id"]          # malformed after a valid start
                    self.put(run, "partial.csv")
                    raise KeyError("original")
        notes = "\n".join(getattr(cm.exception, "__notes__", []))
        self.assertIn("C4.field_type", notes)
        self.assertIn("simulated lock", notes)
        self.assertTrue((run.dir / "partial.csv").exists())

    def test_ordinary_failed_run_keeps_its_failure_evidence(self):
        """A run that fails for its own reason, with a valid manifest, keeps the evidence it recorded."""
        with self.assertRaisesRegex(RuntimeError, "review gate"):
            with self.start("inference") as run:
                self.put(run, "label_kind_changes.csv", b"image_id,true_label\nx,Banana\n")
                raise RuntimeError("review gate")
        self.assertEqual(self.files(run), ["label_kind_changes.csv", "run_manifest.json"])
        m = self.manifest(run)
        self.assertEqual(m["status"], "failed")
        self.assertEqual([o["path"].rsplit("/", 1)[-1] for o in m["outputs"]], ["label_kind_changes.csv"])
        self.assertEqual(self.validate_c4(run)[0], 0)


class UnrelatedRuntimeErrorTest(_Base):
    """Only the Python 3.12 path-resolution RuntimeError (a link loop) counts as a contract-4 failure; any other
    RuntimeError is a programming error and must surface unchanged, never relabelled as ManifestError."""

    def test_unrelated_runtimeerror_from_the_final_check_propagates_unchanged(self):
        run = self.start()
        self.put(run, "reliability_scores.csv")

        def broken_check(*args, **kwargs):
            raise RuntimeError("bug inside the check")
        with mock.patch.object(rm, "check_manifest", broken_check):
            with self.assertRaises(RuntimeError) as cm:
                run.finish()
        self.assertIs(type(cm.exception), RuntimeError)                 # not ManifestError (a RuntimeError subclass)
        self.assertEqual(str(cm.exception), "bug inside the check")
        self.assertFalse((run.dir / "run_manifest.json").exists())

    def test_unrelated_runtimeerror_during_cleanup_propagates_unchanged(self):
        real_unlink = pathlib.Path.unlink

        def unlink(self, *a, **kw):
            if self.name == "a.csv":
                raise RuntimeError("bug during cleanup")
            return real_unlink(self, *a, **kw)
        run = self.start()
        self.put(run, "a.csv").write_bytes(b"changed\n")                 # the final check fails, cleanup starts
        with mock.patch.object(pathlib.Path, "unlink", unlink):
            with self.assertRaises(RuntimeError) as cm:
                run.finish()
        self.assertIs(type(cm.exception), RuntimeError)
        self.assertEqual(str(cm.exception), "bug during cleanup")


class ManifestWriteFailureTest(_Base):
    """A manifest that cannot be written is a different failure from a manifest that fails the check."""

    def test_write_failure_is_an_oserror_not_a_manifest_error_and_keeps_valid_outputs(self):
        run = self.start()
        self.put(run, "reliability_scores.csv")
        (run.dir / "run_manifest.json").write_bytes(b"already here\n")
        with self.assertRaises(FileExistsError) as cm:
            run.finish()
        self.assertNotIsInstance(cm.exception, rm.ManifestError)
        self.assertEqual((run.dir / "run_manifest.json").read_bytes(), b"already here\n")
        self.assertTrue((run.dir / "reliability_scores.csv").exists())

    def test_validation_failure_is_a_manifest_error_not_an_oserror(self):
        run = self.start()
        self.put(run, "reliability_scores.csv").write_bytes(b"changed\n")
        with self.assertRaises(rm.ManifestError) as cm:
            run.finish()
        self.assertNotIsInstance(cm.exception, OSError)

    def test_write_failure_after_a_validation_failure_reports_both(self):
        run = self.start()
        self.put(run, "reliability_scores.csv").write_bytes(b"changed\n")
        (run.dir / "run_manifest.json").write_bytes(b"already here\n")
        with self.assertRaises(FileExistsError) as cm:
            run.finish()
        self.assertIn("C4.output_sha256", "\n".join(getattr(cm.exception, "__notes__", [])))
        self.assertEqual(self.files(run), ["run_manifest.json"])                # outputs still removed


try:
    import _winapi                                      # Windows only: directory junctions need no privilege
    HAVE_JUNCTIONS = hasattr(_winapi, "CreateJunction")
except ImportError:
    HAVE_JUNCTIONS = False


@unittest.skipUnless(os.name == "nt", "real Windows file-system behaviour (locks, read-only attribute, junctions)")
class WindowsCleanupTest(_Base):
    """Real Windows behaviour, no mocks: an output that cannot be deleted must not stop the others, and cleanup must
    never act through a junction that leads out of the run folder."""

    def test_locked_output_is_kept_and_reported_and_the_others_are_removed(self):
        fh = None
        try:
            with self.assertRaises(rm.ManifestError) as cm:
                with self.start() as run:
                    for name in ("a.csv", "b.csv", "c.csv"):
                        self.put(run, name)
                    fh = open(run.dir / "b.csv", "rb")     # Windows refuses to delete a file that is open
                    (run.dir / "a.csv").write_bytes(b"changed\n")
            self.assertEqual(self.files(run), ["b.csv", "run_manifest.json"])
            self.assertIn("b.csv could not be deleted", str(cm.exception))
            self.assertEqual([o["path"].rsplit("/", 1)[-1] for o in self.manifest(run)["outputs"]], ["b.csv"])
        finally:
            if fh:
                fh.close()

    def test_read_only_output_is_kept_and_reported_and_the_others_are_removed(self):
        try:
            with self.assertRaises(rm.ManifestError) as cm:
                with self.start() as run:
                    self.put(run, "a.csv")
                    os.chmod(self.put(run, "b.csv"), stat.S_IREAD)   # Windows read-only attribute
                    self.put(run, "c.csv")
                    (run.dir / "a.csv").write_bytes(b"changed\n")
            self.assertEqual(self.files(run), ["b.csv", "run_manifest.json"])
            self.assertIn("b.csv could not be deleted", str(cm.exception))
        finally:
            os.chmod(run.dir / "b.csv", stat.S_IWRITE | stat.S_IREAD)

    @unittest.skipUnless(HAVE_JUNCTIONS, "directory junctions are not available")
    def test_folder_replaced_by_a_junction_to_outside_is_never_followed(self):
        outside = self.data / "elsewhere"
        outside.mkdir()
        (outside / "x.csv").write_bytes(b"not this run's file\n")
        try:
            with self.assertRaises(rm.ManifestError) as cm:
                with self.start() as run:
                    self.put(run, "sub/x.csv")
                    self.put(run, "z.csv")
                    (run.dir / "sub" / "x.csv").unlink()
                    (run.dir / "sub").rmdir()
                    _winapi.CreateJunction(str(outside), str(run.dir / "sub"))
                    (run.dir / "z.csv").write_bytes(b"changed\n")
            self.assertEqual((outside / "x.csv").read_bytes(), b"not this run's file\n")
            self.assertFalse((run.dir / "z.csv").exists())
            self.assertIn("resolves outside this run's folder", str(cm.exception))
            self.assertEqual(self.manifest(run)["status"], "failed")
        finally:
            if (run.dir / "sub").exists():
                os.rmdir(run.dir / "sub")                   # removes the junction itself, never its target

    @unittest.skipUnless(HAVE_JUNCTIONS, "directory junctions are not available")
    def test_junction_loop_in_an_output_path_does_not_stop_finalization_or_cleanup(self):
        """On Python 3.12, Path.resolve() raises RuntimeError (not OSError) for a link loop; measured on 3.12.10."""
        try:
            with self.assertRaises(rm.ManifestError) as cm:
                with self.start() as run:
                    self.put(run, "sub/x.csv")
                    self.put(run, "z.csv")
                    (run.dir / "sub" / "x.csv").unlink()
                    (run.dir / "sub").rmdir()
                    (run.dir / "tmp").mkdir()
                    _winapi.CreateJunction(str(run.dir / "tmp"), str(run.dir / "sub"))     # sub -> tmp
                    _winapi.CreateJunction(str(run.dir / "sub"), str(run.dir / "loop"))    # loop -> sub
                    os.rmdir(run.dir / "sub")
                    _winapi.CreateJunction(str(run.dir / "loop"), str(run.dir / "sub"))    # sub -> loop -> sub
            self.assertFalse((run.dir / "z.csv").exists())
            self.assertIn("sub/x.csv", str(cm.exception))
            m = self.manifest(run)
            self.assertEqual(m["status"], "failed")
            self.assertEqual([o["path"].rsplit("/", 2)[-2:] for o in m["outputs"]], [["sub", "x.csv"]])
        finally:
            for name in ("sub", "loop"):
                if os.path.lexists(run.dir / name):
                    os.rmdir(run.dir / name)

    @unittest.skipUnless(HAVE_JUNCTIONS, "directory junctions are not available")
    def test_output_replaced_by_a_junction_loop_does_not_stop_finalization_or_cleanup(self):
        """On Python 3.12 the shared contract-4 check itself (common.resolve_inside, frozen) raises RuntimeError when a
        recorded output's own name is a link loop; measured on 3.12.10. Finalization must still clean up and record."""
        try:
            with self.assertRaises(rm.ManifestError) as cm:
                with self.start() as run:
                    for name in ("a.csv", "z.csv", "c.csv"):
                        self.put(run, name)
                    (run.dir / "z.csv").unlink()
                    (run.dir / "tmp").mkdir()
                    _winapi.CreateJunction(str(run.dir / "tmp"), str(run.dir / "z.csv"))   # z.csv -> tmp
                    _winapi.CreateJunction(str(run.dir / "z.csv"), str(run.dir / "loop"))  # loop -> z.csv
                    os.rmdir(run.dir / "z.csv")
                    _winapi.CreateJunction(str(run.dir / "loop"), str(run.dir / "z.csv"))  # z.csv -> loop -> z.csv
                    (run.dir / "tmp").rmdir()
            self.assertFalse((run.dir / "a.csv").exists())
            self.assertFalse((run.dir / "c.csv").exists())
            m = self.manifest(run)
            self.assertEqual(m["status"], "failed")
            listed = [o["path"].rsplit("/", 1)[-1] for o in m["outputs"]]
            # Truthful either way: the junction named z.csv is removed (the link only), or kept, listed and reported.
            if os.path.lexists(run.dir / "z.csv"):
                self.assertEqual(listed, ["z.csv"])
                self.assertIn("z.csv could not be deleted", str(cm.exception))
            else:
                self.assertEqual(listed, [])
            self.assertTrue(os.path.lexists(run.dir / "loop"))     # not an output: never touched
        finally:
            for name in ("z.csv", "loop"):
                if os.path.lexists(run.dir / name):
                    os.rmdir(run.dir / name)


class AllStagesTest(_Base):
    """The same behaviour for all five stages, with each stage's typical (nested) outputs."""

    def test_success_keeps_outputs_and_failure_removes_them_for_every_stage(self):
        for k, (stage, names) in enumerate(STAGE_OUTPUTS.items()):
            with self.subTest(stage=stage, outcome="ok"):
                with self.start(stage, rand=0x0100 + k) as run:
                    for name in names:
                        self.put(run, name)
                self.assertEqual(self.manifest(run)["status"], "ok")
                self.assertTrue(all((run.dir / n).is_file() for n in names))
                code, out = self.validate_c4(run)
                self.assertEqual(code, 0, out)
            with self.subTest(stage=stage, outcome="final check fails"):
                with self.assertRaises(rm.ManifestError):
                    with self.start(stage, rand=0x0200 + k) as run:
                        for name in names:
                            self.put(run, name)
                        (run.dir / names[-1]).write_bytes(b"changed\n")
                self.assertEqual(self.files(run), ["run_manifest.json"])
                self.assertEqual(self.manifest(run)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
