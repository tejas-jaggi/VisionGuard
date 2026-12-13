"""Tests for the collection export run (src/collection/export_team_images.py).

Each refusal is proven to exit with an error and write nothing. A clean export must pass the
contract-3 and contract-4 validators. Synthetic data only, in temporary folders; Git is never run."""
import csv
import datetime as dt
import functools
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
from collection import export_team_images as ex       # noqa: E402
from foundation import run_manifest as rm             # noqa: E402
import collection_fixtures as fx                      # noqa: E402

NOW = lambda: dt.datetime(2026, 12, 5, 18, 0, 0, tzinfo=dt.timezone.utc)


class ExportTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = fx.Workspace(self._tmp.name)
        self.out_root = self.ws.data_root / "outputs" / "collection_export"

    def tearDown(self):
        self._tmp.cleanup()

    def export(self, rand=0x0001):
        path = self.ws.write()
        return ex.export(path, self.ws.data_root, config_root=self.ws.config_root, out=io.StringIO(),
                         git_info=fx.GIT, now=NOW, rand=lambda: rand)

    def read_rows(self, run_dir):
        with open(run_dir / "team_images.csv", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def validator(self, name, target):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "validators" / name), str(target),
                            "--data-root", str(self.ws.data_root)]
                           + (["--config-root", str(self.ws.config_root)] if name == "validate_c3.py" else []),
                           capture_output=True, text=True)
        return p.returncode, p.stdout

    def assertRefused(self, fragment):
        with self.assertRaises(ex.ExportRefused) as cm:
            self.export()
        self.assertIn(fragment, str(cm.exception))
        self.assertFalse(self.out_root.exists(), "a refused export must not create any run folder")

    def edit(self, pid, /, **changes):
        fx.row(self.ws.rows, pid).update(changes)

    def edit_item(self, item_id, **changes):
        for r in self.ws.rows:
            if r["item_id"] == item_id:
                r.update(changes)

    # --- clean export --------------------------------------------------------------------------
    def test_clean_export_passes_contract_3_and_4(self):
        run_dir = self.export()
        self.assertEqual(run_dir.name, "col-20261205-180000-0001")
        code, out = self.validator("validate_c3.py", run_dir / "team_images.csv")
        self.assertEqual(code, 0, out)
        code, out = self.validator("validate_c4.py", run_dir / "run_manifest.json")
        self.assertEqual(code, 0, out)

    def test_only_usable_item_photos_are_exported(self):
        rows = self.read_rows(self.export())
        ids = [r["image_id"] for r in rows]
        self.assertEqual(len(ids), 8)
        self.assertFalse(any("_IDC_" in i for i in ids), "ID-card photos must never be exported")
        self.assertNotIn("C-K-BANA-01_PLN_2", ids, "rejected takes must never be exported")

    def test_columns_and_values(self):
        run_dir = self.export()
        rows = {r["image_id"]: r for r in self.read_rows(run_dir)}
        header = (run_dir / "team_images.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
        self.assertEqual(header, ex.C3_COLS)
        b = rows["C-K-BANA-01_PLN_1"]
        self.assertEqual((b["col_run_id"], b["physical_item_id"], b["split"], b["true_label"]),
                         (run_dir.name, "C-K-BANA-01", "team_dev", "Banana"))
        self.assertEqual((b["category_list_id_at_collection"], b["label_kind_at_collection"]), ("FX4-a", "known"))
        self.assertEqual(b["relative_path"], "team_photos/images/C-K-BANA-01_PLN_1.jpg")
        u = rows["C-U-ZZAA-01_BAG_1"]
        self.assertEqual((u["true_label"], u["label_kind_at_collection"]), ("UNF:ZZAA", "unfamiliar"))

    def test_run_manifest_records_list_inputs_and_output(self):
        run_dir = self.export()
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["stage"], m["status"], m["category_list_id"]), ("collection_export", "ok", "FX4-a"))
        self.assertNotIn("upstream_run_ids", m)
        paths = [e["path"] for e in m["inputs"]]
        self.assertEqual(paths[0], "team_photos/collection_manifest.csv")
        self.assertEqual(len(paths), 9)
        self.assertEqual([e["path"] for e in m["outputs"]], [f"outputs/collection_export/{run_dir.name}/team_images.csv"])

    def test_rerun_gets_a_new_folder_and_never_overwrites(self):
        first = self.export(rand=0x0001)
        before = (first / "team_images.csv").read_bytes()
        second = self.export(rand=0x0002)
        self.assertNotEqual(first, second)
        self.assertEqual((first / "team_images.csv").read_bytes(), before)

    def test_cli_exports_and_refuses(self):
        self.ws.write()
        args = [sys.executable, "-I", "-B", str(REPO / "src" / "collection" / "export_team_images.py"),
                str(self.ws.manifest), "--data-root", str(self.ws.data_root), "--config-root", str(self.ws.config_root)]
        p = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("RESULT: OK", p.stdout)
        self.edit("C-K-BANA-01_PLN_1", label_verified="")
        self.ws.write()
        p = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("RESULT: REFUSED", p.stdout)

    # --- command line: REFUSED before any run folder, FAILED once the run has started -----------
    CLI_RUN = "col-20261205-180000-0c11"

    def cli(self, data_root=None):
        """Run main() in this process (fixed clock, Git stub, run id 0c11) on the written manifest, optionally from
        a copy of the data root; return (exit code, printed text). An uncaught exception propagates."""
        manifest, data_root = self.ws.manifest, Path(data_root or self.ws.data_root)
        manifest = data_root / manifest.relative_to(self.ws.data_root)
        stub = functools.partial(ex.export, git_info=fx.GIT, now=NOW, rand=lambda: 0x0c11)
        buf = io.StringIO()
        with mock.patch.object(ex, "export", stub), redirect_stdout(buf):
            code = ex.main([str(manifest), "--data-root", str(data_root), "--config-root", str(self.ws.config_root)])
        return code, buf.getvalue()

    def assertResult(self, out, expected):
        """The command prints exactly one RESULT line, and it is the last line."""
        self.assertEqual([line for line in out.splitlines() if line.startswith("RESULT:")], [expected], out)
        self.assertTrue(out.endswith(expected + "\n"), out)

    def failed_run(self):
        """The CLI run's folder: its file names and its run manifest."""
        run_dir = self.out_root / self.CLI_RUN
        return (sorted(p.name for p in run_dir.iterdir()),
                json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")))

    def self_check_fails(self):
        real = ex.validate_c3.validate

        def failing(csv_path, *args, **kwargs):
            report = real(csv_path, *args, **kwargs)
            report.error("C3.synthetic", "self-check failure injected by the test")
            return report
        return mock.patch.object(ex.validate_c3, "validate", failing)

    def test_cli_start_refusal_is_refused_without_traceback(self):
        """Run.start's refusal (here: a data root inside the config root) is reported, not a traceback."""
        self.ws.write()
        inside = self.ws.config_root / "data"
        shutil.copytree(self.ws.data_root, inside)
        tree = lambda: sorted(p.relative_to(self._tmp.name).as_posix() for p in Path(self._tmp.name).rglob("*"))
        before = tree()
        code, out = self.cli(data_root=inside)
        self.assertEqual(code, 1, out)
        self.assertIn("ERROR [EXPORT.run_start] data root ", out)
        self.assertIn("is inside the repository", out)
        self.assertResult(out, "RESULT: REFUSED")
        self.assertEqual(tree(), before, "a refused run must not create any folder or file")

    def test_cli_manifest_refusal_prints_one_result_line(self):
        """A real manifest refusal (an unverified label) embeds the manifest validator's report, whose own
        RESULT: INCOMPLETE line used to be printed before RESULT: REFUSED. The report is kept, indented."""
        self.edit("C-K-BANA-01_PLN_1", label_verified="")
        self.ws.write()
        code, out = self.cli()
        self.assertEqual(code, 1, out)
        self.assertResult(out, "RESULT: REFUSED")
        self.assertIn("ERROR [EXPORT.refused] manifest is INCOMPLETE; nothing exported", out)
        self.assertIn("    INCOMPLETE [M.label_unverified] row 3: C-K-BANA-01_PLN_1", out)   # the refusal details,
        self.assertIn("    RESULT: INCOMPLETE (1 incomplete", out)                          # kept (indented)
        self.assertFalse(self.out_root.exists(), "a refused export must not create any run folder")

    def test_cli_final_manifest_failure_is_reported_as_failed(self):
        """The final contract-4 check fails (team_images.csv changed after the self-check): finish() deletes the
        recorded output, and the command relays that, reports FAILED and does not claim kept evidence."""
        self.ws.write()
        real = ex.validate_c3.validate

        def check_then_change(csv_path, *args, **kwargs):
            report = real(csv_path, *args, **kwargs)
            with open(csv_path, "ab") as fh:
                fh.write(b"changed after the self-check\n")
            return report
        with mock.patch.object(ex.validate_c3, "validate", check_then_change):
            code, out = self.cli()
        self.assertEqual(code, 1, out)
        self.assertIn("ERROR [EXPORT.failed] [C4.output_sha256]", out)
        self.assertIn("(recorded outputs were deleted)", out)
        self.assertNotIn("is kept", out)
        self.assertNotIn("RESULT: OK", out)
        self.assertResult(out, "RESULT: FAILED")
        names, m = self.failed_run()
        self.assertEqual((names, m["status"], m["outputs"]), (["run_manifest.json"], "failed", []))

    def test_cli_self_check_failure_is_failed_and_keeps_evidence(self):
        """A failed contract-3 self-check keeps team_images.csv, listed with its hash, as failure evidence."""
        self.ws.write()
        with self.self_check_fails():
            code, out = self.cli()
        self.assertEqual(code, 1, out)
        self.assertIn("ERROR [EXPORT.failed] written team_images.csv fails contract 3 (run marked failed)", out)
        self.assertIn("C3.synthetic", out)
        self.assertIn(f"INFO team_images.csv is kept in the failed run folder {self.CLI_RUN} as failure evidence", out)
        self.assertNotIn("deleted", out)
        self.assertNotIn("NOTE:", out)
        self.assertResult(out, "RESULT: FAILED")
        names, m = self.failed_run()
        self.assertEqual((names, m["status"]), (["run_manifest.json", "team_images.csv"], "failed"))
        self.assertEqual([e["path"] for e in m["outputs"]], [f"outputs/collection_export/{self.CLI_RUN}/team_images.csv"])
        code, out = self.validator("validate_c4.py", self.out_root / self.CLI_RUN / "run_manifest.json")
        self.assertEqual(code, 0, out)                                       # the kept file matches its hash

    def test_cli_self_check_failure_does_not_claim_evidence_the_final_check_removed(self):
        """If the failed run's final check also fails, finish() deletes team_images.csv; the command must then say
        it is NOT there and print the attached finalization note."""
        self.ws.write()
        real = rm.check_manifest

        def failing_final_check(m, data_root, manifest_path=None):
            rep = real(m, data_root, manifest_path)
            if m.get("status") == "failed":                                  # the final check, not Run.start's
                rep.error("C4.simulated", "simulated final-check failure")
            return rep
        with self.self_check_fails(), mock.patch.object(rm, "check_manifest", failing_final_check):
            code, out = self.cli()
        self.assertEqual(code, 1, out)
        self.assertIn("ERROR [EXPORT.failed] written team_images.csv fails contract 3", out)
        self.assertIn(f"INFO team_images.csv is NOT in the failed run folder {self.CLI_RUN}", out)
        self.assertNotIn("is kept", out)
        self.assertIn("NOTE: run manifest finalization also failed: ManifestError: [C4.simulated]", out)
        self.assertResult(out, "RESULT: FAILED")
        names, m = self.failed_run()
        self.assertEqual((names, m["status"], m["outputs"]), (["run_manifest.json"], "failed", []))

    def test_cli_unexpected_error_propagates(self):
        """A programming error is not caught: main() raises it and prints no RESULT line (the run is still
        recorded as failed by the run-manifest helper)."""
        self.ws.write()

        def broken(*args, **kwargs):
            raise KeyError("synthetic programming error")
        buf = io.StringIO()
        with mock.patch.object(ex, "build_rows", broken), redirect_stdout(buf):
            with self.assertRaises(KeyError):
                ex.main([str(self.ws.manifest), "--data-root", str(self.ws.data_root),
                         "--config-root", str(self.ws.config_root)])
        self.assertNotIn("RESULT:", buf.getvalue())
        self.assertEqual(len(list(self.out_root.iterdir())), 1)
        run_dir = next(self.out_root.iterdir())
        self.assertEqual(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["status"], "failed")

    def test_cli_unexpected_error_ends_with_a_visible_traceback(self):
        """The same programming error through the real command line: exit 1, a traceback on stderr, no RESULT."""
        self.ws.write()
        code = ("import functools, sys; sys.path.insert(0, sys.argv.pop(1))\n"
                "from collection import export_team_images as m\n"
                "def broken(*a, **k): raise KeyError('synthetic programming error')\n"
                "m.build_rows = broken\n"
                "m.export = functools.partial(m.export, git_info=lambda root: ('0' * 40, False))   # no Git\n"
                "sys.exit(m.main(sys.argv[1:]))\n")
        p = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(REPO / "src"), str(self.ws.manifest),
                            "--data-root", str(self.ws.data_root), "--config-root", str(self.ws.config_root)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("Traceback (most recent call last)", p.stderr)
        self.assertIn("KeyError: 'synthetic programming error'", p.stderr)
        self.assertNotIn("RESULT:", p.stdout)

    # --- refusals: exit 1 and nothing written --------------------------------------------------
    def test_refuses_pilot_rows(self):
        self.edit("C-K-BANA-01_CLT_1", photo_id="P-K-BANA-01_CLT_1", item_id="P-K-BANA-01", phase="P")
        self.assertRefused("M.no_pilot")

    def test_refuses_unverified_labels(self):
        self.edit("C-K-GRSM-01_HND_1", label_verified="")
        self.assertRefused("INCOMPLETE")

    def test_refuses_label_disagreement(self):
        self.edit("C-K-GRSM-01_HND_1", label_verified="no")
        self.assertRefused("M.label_verified")

    def test_refuses_missing_verifier(self):
        self.edit("C-K-GRSM-01_HND_1", verifier="", label_verified="")
        self.assertRefused("M.label_unverified")

    def test_refuses_missing_category_list(self):
        self.edit("C-K-BANA-01_CLT_1", category_list_id_at_collection="")
        self.assertRefused("category_list_id_at_collection is empty")

    def test_refuses_unknown_category_list(self):
        self.edit_item("C-U-ZZAA-01", category_list_id_at_collection="FX9-none")
        self.assertRefused("M.unknown_category_list")

    def test_refuses_item_in_both_splits(self):
        self.edit("C-K-YONI-01_CLT_1", role="team_dev")
        self.assertRefused("M.item_split_separation")

    def test_refuses_unfamiliar_item_in_dev(self):
        self.edit_item("C-U-ZZAA-01", role="team_dev")
        self.assertRefused("M.unfamiliar_in_dev")

    def test_refuses_several_collection_time_lists(self):
        self.edit_item("C-K-YONI-01", category_list_id_at_collection="FX4-c")
        self.assertRefused("2 collection-time category lists")

    def test_refuses_manifest_outside_data_root(self):
        self.ws.write()
        outside = self.ws.base / "elsewhere.csv"
        outside.write_bytes(self.ws.manifest.read_bytes())
        with self.assertRaises(ex.ExportRefused):
            ex.export(outside, self.ws.data_root, config_root=self.ws.config_root, out=io.StringIO(), git_info=fx.GIT)
        self.assertFalse(self.out_root.exists())

    def test_refuses_manifest_with_only_rejected_or_id_card_rows(self):
        for r in self.ws.rows:
            if r["capture_type"] == "photo":
                r.update(usable="no", reject_reason="blurry", verifier="", label_verified="", label_source="")
        self.assertRefused("no usable item photos")

    def test_rejected_takes_and_id_cards_are_skipped_not_refused(self):
        self.assertEqual(sum(1 for r in self.ws.rows if r["usable"] == "no"), 1)
        self.export()                                   # does not raise

    def test_corrupt_rejected_take_does_not_block_export(self):
        b = self.ws.images["C-K-BANA-01_PLN_2"]
        self.ws.images["C-K-BANA-01_PLN_2"] = b[: len(b) // 2]
        rows = self.read_rows(self.export())
        self.assertNotIn("C-K-BANA-01_PLN_2", [r["image_id"] for r in rows])

    def test_refuses_inconsistent_unfamiliar_strata(self):
        cfg = self.ws.config_root / "configs" / "collection" / "allowed_values.json"
        cfg.write_text(json.dumps(dict(fx.COLLECTION_CFG, unfamiliar_codes_grocery=["ZZAA", "ZZOD"])), encoding="utf-8")
        self.assertRefused("M.unfamiliar_strata")

    def test_contract_3_unchanged_and_strata_reported(self):
        buf = io.StringIO()
        path = self.ws.write()
        run_dir = ex.export(path, self.ws.data_root, config_root=self.ws.config_root, out=buf,
                            git_info=fx.GIT, now=NOW, rand=lambda: 1)
        header = (run_dir / "team_images.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
        self.assertEqual(header, ex.C3_COLS)                         # contract 3 columns unchanged
        self.assertIn("INFO unfamiliar photos by stratum: grocery_unfamiliar 2, out_of_domain 0", buf.getvalue())

    def test_out_of_domain_item_is_exported_and_counted(self):
        fx.add_unfamiliar_item(self.ws, "C-U-ZZOD-01", "ZZOD")
        buf = io.StringIO()
        run_dir = ex.export(self.ws.write(), self.ws.data_root, config_root=self.ws.config_root, out=buf,
                            git_info=fx.GIT, now=NOW, rand=lambda: 1)
        rows = {r["image_id"]: r for r in self.read_rows(run_dir)}
        self.assertEqual(rows["C-U-ZZOD-01_PLN_1"]["true_label"], "UNF:ZZOD")
        self.assertEqual(rows["C-U-ZZOD-01_PLN_1"]["label_kind_at_collection"], "unfamiliar")
        self.assertNotIn("C-U-ZZOD-01_IDC_1", rows)
        self.assertIn("INFO unfamiliar photos by stratum: grocery_unfamiliar 2, out_of_domain 2", buf.getvalue())
        code, out = self.validator("validate_c3.py", run_dir / "team_images.csv")
        self.assertEqual(code, 0, out)

    def test_refuses_malformed_unfamiliar_codes_without_a_run_folder(self):
        cfg = self.ws.config_root / "configs" / "collection" / "allowed_values.json"
        for bad in (dict(unfamiliar_codes=None),
                    dict(unfamiliar_codes=["ZZAA", "ZZOD", "zz-a"], unfamiliar_codes_grocery=["ZZAA", "zz-a"])):
            with self.subTest(bad=bad):
                cfg.write_text(json.dumps(dict(fx.COLLECTION_CFG, **bad)), encoding="utf-8")
                self.assertRefused("M.unfamiliar_strata")

    def test_refuses_gps_in_corrupt_rejected_take(self):
        self.ws.images["C-K-BANA-01_PLN_2"] = fx.truncated(fx.gps_jpeg_bytes())
        self.assertRefused("M.no_gps")

    def test_source_photos_are_never_modified(self):
        self.ws.write()
        before = {p: p.read_bytes() for p in (self.ws.data_root / fx.IMAGES_DIR).iterdir()}
        self.export()
        after = {p: p.read_bytes() for p in (self.ws.data_root / fx.IMAGES_DIR).iterdir()}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
