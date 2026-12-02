"""Tests for the collection export run (src/collection/export_team_images.py).

Each refusal is proven to exit with an error and write nothing. A clean export must pass the
contract-3 and contract-4 validators. Synthetic data only, in temporary folders; Git is never run."""
import csv
import datetime as dt
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
from collection import export_team_images as ex       # noqa: E402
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
        self.assertFalse(any("_ID_" in i for i in ids), "ID-card photos must never be exported")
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

    # --- refusals: exit 1 and nothing written --------------------------------------------------
    def test_refuses_pilot_rows(self):
        self.edit("C-K-BANA-01_CLT_1", photo_id="P-K-BANA-01_CLT_1", item_id="P-K-BANA-01", phase="P")
        self.assertRefused("M.no_pilot")

    def test_refuses_unverified_labels(self):
        self.edit("C-K-GRSM-01_HND_1", label_verified="no")
        self.assertRefused("INCOMPLETE")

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
            if r["capture_type"] == "item":
                r.update(usable="no", reject_reason="blurry", verifier="", label_verified="", label_source="")
        self.assertRefused("no usable item photos")

    def test_rejected_takes_and_id_cards_are_skipped_not_refused(self):
        self.assertEqual(sum(1 for r in self.ws.rows if r["usable"] == "no"), 1)
        self.export()                                   # does not raise


if __name__ == "__main__":
    unittest.main()
