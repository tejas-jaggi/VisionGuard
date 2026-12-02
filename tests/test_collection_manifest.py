"""Tests for the full-collection manifest validator (src/collection/validate_manifest.py).

Synthetic data only (tests/collection_fixtures.py), in temporary folders."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
from collection import validate_manifest as vm        # noqa: E402
import collection_fixtures as fx                      # noqa: E402


class ManifestValidatorTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = fx.Workspace(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_validate(self):
        path = self.ws.write()
        rep, _ = vm.validate(path, self.ws.data_root, self.ws.config_root, fx.IMAGES_DIR)
        return rep

    def assertFails(self, check):
        rep = self.run_validate()
        self.assertEqual(rep.status, "FAIL")
        self.assertTrue(rep.has(check), f"expected {check}, got {rep.errors}")
        return rep

    def edit(self, pid, /, **changes):
        fx.row(self.ws.rows, pid).update(changes)

    def edit_item(self, item_id, **changes):
        for r in self.ws.rows:
            if r["item_id"] == item_id:
                r.update(changes)

    # --- outcomes -------------------------------------------------------------------------------
    def test_clean_manifest_passes(self):
        rep = self.run_validate()
        self.assertEqual(rep.status, "PASS", rep.errors + rep.incomplete)
        self.assertEqual(rep.warnings, [])

    def test_cli_exit_codes_pass_fail_incomplete(self):
        def cli():
            p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "src" / "collection" / "validate_manifest.py"),
                                str(self.ws.manifest), "--data-root", str(self.ws.data_root),
                                "--config-root", str(self.ws.config_root)], capture_output=True, text=True)
            return p.returncode, p.stdout
        self.ws.write()
        self.assertEqual(cli()[0], 0)
        self.edit("C-K-BANA-01_PLN_1", label_verified="")
        self.ws.write()
        code, out = cli()
        self.assertEqual(code, 2, out)
        self.assertIn("RESULT: INCOMPLETE", out)
        self.edit("C-K-BANA-01_PLN_1", verifier="ab")
        self.ws.write()
        self.assertEqual(cli()[0], 1)

    def test_unverified_label_is_incomplete_not_fail(self):
        self.edit("C-K-GRSM-01_HND_1", label_verified="no")
        self.edit("C-K-YONI-01_BAG_1", verifier="", label_verified="")
        rep = self.run_validate()
        self.assertEqual(rep.status, "INCOMPLETE")
        self.assertEqual(len(rep.incomplete), 2)

    def test_rejected_take_without_verifier_is_not_incomplete(self):
        self.assertEqual(fx.row(self.ws.rows, "C-K-BANA-01_PLN_2")["usable"], "no")
        self.assertEqual(self.run_validate().status, "PASS")

    # --- refusals ------------------------------------------------------------------------------
    def test_pilot_row_fails(self):
        self.edit("C-K-BANA-01_CLT_1", photo_id="P-K-BANA-01_CLT_1", item_id="P-K-BANA-01", phase="P")
        self.assertFails("M.no_pilot")

    def test_pilot_role_value_fails(self):
        self.edit_item("C-K-BANA-01", role="dev")
        self.assertFails("M.role")

    def test_item_in_both_splits_fails(self):
        self.edit("C-K-YONI-01_CLT_1", role="team_dev")
        self.assertFails("M.item_split_separation")

    def test_unfamiliar_item_in_dev_fails(self):
        self.edit_item("C-U-ZZAA-01", role="team_dev")
        self.assertFails("M.unfamiliar_in_dev")

    def test_verifier_equal_to_collector_ignoring_case_and_dots_fails(self):
        self.edit("C-K-GRSM-01_PLN_1", verifier="e.f.")
        self.assertFails("M.verifier_differs")

    def test_missing_category_list_fails(self):
        self.edit("C-K-BANA-01_CLT_1", category_list_id_at_collection="")
        self.assertFails("M.required_field")

    def test_unknown_category_list_fails(self):
        self.edit_item("C-U-ZZAA-01", category_list_id_at_collection="FX9-none")
        self.assertFails("M.unknown_category_list")

    def test_category_list_differs_within_item_fails(self):
        self.edit("C-K-BANA-01_CLT_1", category_list_id_at_collection="FX4-c")
        self.assertFails("M.item_consistency")

    def test_known_class_not_in_its_list_fails(self):
        self.edit_item("C-K-BANA-01", category_list_id_at_collection="FX4-c", gsd_class="Lemon")
        self.assertFails("M.gsd_class")

    def test_unconfigured_unfamiliar_code_fails(self):
        self.edit_item("C-U-ZZAA-01", unfamiliar_type="ZZBB")
        self.assertFails("M.unfamiliar_type")

    def test_known_item_with_unfamiliar_type_fails(self):
        self.edit("C-K-BANA-01_PLN_1", unfamiliar_type="ZZAA")
        self.assertFails("M.must_be_blank")

    def test_kind_not_matching_item_id_fails(self):
        self.edit_item("C-U-ZZAA-01", kind="K", gsd_class="Banana", unfamiliar_type="")
        self.assertFails("M.kind")

    def test_photo_id_not_matching_condition_fails(self):
        self.edit("C-K-BANA-01_CLT_1", condition="HND")
        self.assertFails("M.photo_naming")

    def test_unknown_condition_fails(self):
        self.edit("C-K-BANA-01_CLT_1", condition="XXX", photo_id="C-K-BANA-01_XXX_1")
        self.ws.images["C-K-BANA-01_XXX_1"] = self.ws.images.pop("C-K-BANA-01_CLT_1")
        self.assertFails("M.condition")

    def test_rejected_take_needs_reason(self):
        self.edit("C-K-BANA-01_PLN_2", reject_reason="")
        self.assertFails("M.required_field")

    def test_usable_item_photo_needs_label_source(self):
        self.edit("C-K-GRSM-01_PLN_1", label_source="")
        self.assertFails("M.required_field")

    def test_duplicate_photo_id_fails(self):
        self.ws.rows.append(dict(fx.row(self.ws.rows, "C-K-GRSM-01_PLN_1")))
        self.assertFails("M.photo_id_unique")

    def test_full_name_instead_of_initials_fails(self):
        self.edit("C-K-GRSM-01_PLN_1", collector="Somebody Longname")
        self.assertFails("M.initials_only")

    def test_impossible_date_fails(self):
        self.edit("C-K-GRSM-01_PLN_1", captured_date="2026-02-30")
        self.assertFails("M.captured_date")

    def test_wrong_header_fails(self):
        path = self.ws.write()
        text = path.read_text(encoding="utf-8").replace("label_source", "source", 1)
        path.write_text(text, encoding="utf-8")
        rep, _ = vm.validate(path, self.ws.data_root, self.ws.config_root, fx.IMAGES_DIR)
        self.assertTrue(rep.has("M.header"))

    # --- photo files ---------------------------------------------------------------------------
    def test_missing_usable_photo_fails(self):
        self.ws.images["C-K-GRSM-01_HND_1"] = None
        self.edit("C-K-GRSM-01_HND_1", sha256="0" * 64)
        self.assertFails("M.file_missing")

    def test_missing_rejected_take_file_is_fine(self):
        self.ws.images["C-K-BANA-01_PLN_2"] = None
        self.assertEqual(self.run_validate().status, "PASS")

    def test_sha256_mismatch_fails(self):
        self.edit("C-K-BANA-01_CLT_1", sha256="a" * 64)
        self.assertFails("M.sha256_file")

    def test_duplicate_file_content_fails_even_for_a_rejected_take(self):
        self.ws.images["C-K-BANA-01_PLN_2"] = self.ws.images["C-K-BANA-01_PLN_1"]
        self.assertFails("M.duplicate_file")

    def test_truncated_jpeg_fails(self):
        b = self.ws.images["C-K-YONI-01_BAG_1"]
        self.ws.images["C-K-YONI-01_BAG_1"] = b[: len(b) // 2]
        self.assertFails("M.jpeg_integrity")

    def test_png_named_jpg_fails(self):
        self.ws.images["C-K-YONI-01_BAG_1"] = fx.png_bytes()
        self.assertFails("M.jpeg_integrity")

    def test_gps_coordinates_fail(self):
        self.ws.images["C-U-ZZAA-01_PLN_1"] = fx.gps_jpeg_bytes()
        self.assertFails("M.no_gps")

    def test_gps_in_id_card_photo_fails(self):
        self.ws.images["C-K-BANA-01_ID_1"] = fx.gps_jpeg_bytes()
        self.assertFails("M.no_gps")

    # --- warnings ------------------------------------------------------------------------------
    def test_item_without_id_card_warns(self):
        self.ws.rows = [r for r in self.ws.rows if r["photo_id"] != "C-K-GRSM-01_ID_1"]
        rep = self.run_validate()
        self.assertEqual(rep.status, "PASS")
        self.assertTrue(any(c == "M.no_id_card" for c, _ in rep.warnings))

    def test_validator_never_modifies_inputs(self):
        path = self.ws.write()
        before = {p: p.read_bytes() for p in self.ws.data_root.rglob("*") if p.is_file()}
        vm.validate(path, self.ws.data_root, self.ws.config_root, fx.IMAGES_DIR)
        after = {p: p.read_bytes() for p in self.ws.data_root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
