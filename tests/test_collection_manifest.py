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
        self.edit("C-K-GRSM-01_HND_1", label_verified="")
        self.edit("C-K-YONI-01_BAG_1", verifier="", label_verified="")
        rep = self.run_validate()
        self.assertEqual(rep.status, "INCOMPLETE")
        self.assertEqual(len(rep.incomplete), 2)

    def test_label_verified_other_than_blank_or_yes_fails(self):
        self.edit("C-K-GRSM-01_HND_1", label_verified="no")       # pilot kit: resolve the disagreement first
        self.assertFails("M.label_verified")

    def test_label_verified_yes_without_verifier_fails(self):
        self.edit("C-K-GRSM-01_HND_1", verifier="")
        self.assertFails("M.label_verified")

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

    def test_id_card_row_needs_condition_idc(self):
        self.edit("C-K-BANA-01_IDC_1", condition="PLN")
        self.assertFails("M.condition")

    def test_old_capture_type_values_fail(self):
        self.edit("C-K-BANA-01_IDC_1", capture_type="id_card")
        self.assertFails("M.capture_type")

    def test_idc_is_not_an_item_photo_condition(self):
        self.edit("C-K-BANA-01_CLT_1", condition="IDC", photo_id="C-K-BANA-01_IDC_2")
        self.ws.images["C-K-BANA-01_IDC_2"] = self.ws.images.pop("C-K-BANA-01_CLT_1")
        self.assertFails("M.condition")

    def test_idc_is_refused_as_item_condition_even_if_configured(self):
        self._with_cfg(condition_codes=["PLN", "CLT", "HND", "BAG", "IDC"])
        self.edit("C-K-BANA-01_CLT_1", condition="IDC", photo_id="C-K-BANA-01_IDC_2")
        self.ws.images["C-K-BANA-01_IDC_2"] = self.ws.images.pop("C-K-BANA-01_CLT_1")
        self.assertFails("M.condition")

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

    def test_duplicate_content_between_usable_photos_fails(self):
        self.ws.images["C-K-GRSM-01_HND_1"] = self.ws.images["C-K-GRSM-01_PLN_1"]
        self.assertFails("M.duplicate_file")

    def test_rejected_take_duplicate_is_a_warning_not_a_failure(self):
        self.ws.images["C-K-BANA-01_PLN_2"] = self.ws.images["C-K-BANA-01_PLN_1"]
        rep = self.run_validate()
        self.assertEqual(rep.status, "PASS", rep.errors)
        self.assertTrue(any(c == "M.rejected_take_file" for c, _ in rep.warnings))

    def test_corrupt_rejected_take_is_skipped_with_a_warning(self):
        b = self.ws.images["C-K-BANA-01_PLN_2"]
        self.ws.images["C-K-BANA-01_PLN_2"] = b[: len(b) // 2]
        self.edit("C-K-BANA-01_PLN_2", sha256="b" * 64)
        rep = self.run_validate()
        self.assertEqual(rep.status, "PASS", rep.errors)
        self.assertGreaterEqual(sum(1 for c, _ in rep.warnings if c == "M.rejected_take_file"), 2)

    def test_gps_in_rejected_take_still_fails(self):
        self.ws.images["C-K-BANA-01_PLN_2"] = fx.gps_jpeg_bytes()
        self.assertFails("M.no_gps")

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

    def test_truncated_gps_jpeg_as_rejected_take_fails(self):
        self.ws.images["C-K-BANA-01_PLN_2"] = fx.truncated(fx.gps_jpeg_bytes())
        self.assertFails("M.no_gps")

    def test_heic_renamed_as_rejected_take_fails_location_unknown(self):
        self.ws.images["C-K-BANA-01_PLN_2"] = fx.heic_like_bytes()
        rep = self.assertFails("M.no_gps")
        self.assertTrue(any("cannot be ruled out" in m for c, m in rep.errors if c == "M.no_gps"))

    def test_truncated_clean_rejected_take_passes_with_warning(self):
        self.ws.images["C-K-BANA-01_PLN_2"] = fx.truncated(self.ws.images["C-K-BANA-01_PLN_2"])
        self.edit("C-K-BANA-01_PLN_2", sha256="")
        rep = self.run_validate()
        self.assertEqual(rep.status, "PASS", rep.errors)
        self.assertTrue(any(c == "M.rejected_take_file" for c, _ in rep.warnings))

    def test_truncated_gps_jpeg_as_usable_photo_reports_gps(self):
        self.ws.images["C-K-GRSM-01_PLN_1"] = fx.truncated(fx.gps_jpeg_bytes())
        self.edit("C-K-GRSM-01_PLN_1", sha256="")
        rep = self.assertFails("M.no_gps")
        self.assertTrue(rep.has("M.jpeg_integrity"))

    def test_gps_in_id_card_photo_fails(self):
        self.ws.images["C-K-BANA-01_IDC_1"] = fx.gps_jpeg_bytes()
        self.assertFails("M.no_gps")

    # --- warnings ------------------------------------------------------------------------------
    def test_item_without_id_card_warns(self):
        self.ws.rows = [r for r in self.ws.rows if r["photo_id"] != "C-K-GRSM-01_IDC_1"]
        rep = self.run_validate()
        self.assertEqual(rep.status, "PASS")
        self.assertTrue(any(c == "M.no_id_card" for c, _ in rep.warnings))

    # --- unfamiliar strata (A-19/A-26): config only, contract 3 unchanged -------------------------
    def _with_cfg(self, **cfg):
        self._tmp.cleanup()
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = fx.Workspace(self._tmp.name, collection_cfg=dict(fx.COLLECTION_CFG, **cfg))

    def test_code_in_both_strata_fails(self):
        self._with_cfg(unfamiliar_codes_out_of_domain=["ZZOD", "ZZAA"])
        self.assertFails("M.unfamiliar_strata")

    def test_unfamiliar_code_without_stratum_fails(self):
        self._with_cfg(unfamiliar_codes_grocery=[])
        self.assertFails("M.unfamiliar_strata")

    def test_stratum_code_not_in_unfamiliar_codes_fails(self):
        self._with_cfg(unfamiliar_codes_grocery=["ZZAA", "ZZXX"])
        self.assertFails("M.unfamiliar_strata")

    def test_strata_mapping(self):
        from collection import strata as st
        m = st.unfamiliar_strata(fx.COLLECTION_CFG)
        self.assertEqual(st.stratum_of("UNF:ZZAA", m), st.GROCERY)
        self.assertEqual(st.stratum_of("UNF:ZZOD", m), st.OUT_OF_DOMAIN)
        with self.assertRaises(ValueError):
            st.stratum_of("Banana", m)
        with self.assertRaises(ValueError):
            st.stratum_of("UNF:ZZZZ", m)
        with self.assertRaises(ValueError):
            st.unfamiliar_strata(dict(fx.COLLECTION_CFG, unfamiliar_codes_grocery=[]))

    def test_malformed_unfamiliar_code_configs_fail_cleanly(self):
        for bad in (dict(unfamiliar_codes=None), dict(unfamiliar_codes="ZZAA"),
                    dict(unfamiliar_codes=["ZZAA", "ZZOD", "zz-a"], unfamiliar_codes_grocery=["ZZAA", "zz-a"]),
                    dict(unfamiliar_codes=["ZZAA", "ZZOD", ""], unfamiliar_codes_grocery=["ZZAA", ""]),
                    dict(unfamiliar_codes=["ZZAA", "ZZOD", "ZZAA"]),
                    dict(unfamiliar_codes_out_of_domain=None)):
            with self.subTest(bad=bad):
                self._with_cfg(**bad)
                self.assertFails("M.unfamiliar_strata")          # a clear error, never a crash

    def test_malformed_condition_or_known_code_config_fails_cleanly(self):
        for bad in (dict(condition_codes=None), dict(known_item_codes=None), dict(known_item_codes=["BANA"]),
                    dict(known_item_codes={"bana": "Banana"}), dict(known_item_codes={"BANA": "Banana", "LEMO": "Banana"})):
            with self.subTest(bad=bad):
                self._with_cfg(**bad)
                self.assertFails("M.config")

    def test_unfamiliar_type_must_equal_item_code(self):
        self.edit_item("C-U-ZZAA-01", unfamiliar_type="ZZOD")       # configured code, wrong stratum for this item
        self.assertFails("M.item_code")

    def test_known_class_must_match_item_code(self):
        self.edit_item("C-K-BANA-01", gsd_class="Lemon")            # Lemon is in FX4-a, but BANA means Banana
        self.assertFails("M.item_code")

    def test_known_item_code_must_be_configured(self):
        cfg = dict(fx.COLLECTION_CFG["known_item_codes"])
        del cfg["BANA"]
        self._with_cfg(known_item_codes=cfg)
        self.assertFails("M.item_code")

    def test_idc_photo_row_message_names_the_id_card_rule(self):
        self.edit("C-K-BANA-01_CLT_1", condition="IDC", photo_id="C-K-BANA-01_IDC_2")
        self.ws.images["C-K-BANA-01_IDC_2"] = self.ws.images.pop("C-K-BANA-01_CLT_1")
        rep = self.assertFails("M.condition")
        self.assertTrue(any("ID-card condition" in m for c, m in rep.errors if c == "M.condition"))

    def test_repository_known_item_codes_match_the_draft_category_list(self):
        import csv
        import json
        cfg = json.loads((REPO / "configs" / "collection" / "allowed_values.json").read_text(encoding="utf-8"))
        with open(REPO / "configs" / "categories" / "K37-draft.csv", encoding="utf-8", newline="") as fh:
            names = {r["class_name"] for r in csv.DictReader(fh)}
        codes = cfg["known_item_codes"]
        self.assertEqual(set(codes.values()), names)
        self.assertEqual(len(set(codes.values())), len(codes))

    def test_unfamiliar_acceptance_handles_empty_strata(self):
        from fractions import Fraction as F
        from collection import strata as st
        self.assertEqual(st.unfamiliar_acceptance(3, 40, 1, 8), (F(40, 48), F(4, 48)))
        q, a_u = st.unfamiliar_acceptance(3, 40, 1, 8)               # equals A-19's q*A_G + (1-q)*A_O
        self.assertEqual(a_u, q * F(3, 40) + (1 - q) * F(1, 8))
        self.assertEqual(st.unfamiliar_acceptance(0, 0, 2, 8), (F(0), F(2, 8)))   # no grocery photos: no NaN
        self.assertEqual(st.unfamiliar_acceptance(5, 40, 0, 0), (F(1), F(5, 40)))  # no out-of-domain photos: q = 1
        self.assertEqual(st.unfamiliar_acceptance(0, 0, 0, 0), (None, None))      # no unfamiliar photos at all
        for bad in ((-1, 2, 0, 0), (3, 2, 0, 0), (1.0, 2, 0, 0), (True, 2, 0, 0)):
            with self.assertRaises(ValueError):
                st.unfamiliar_acceptance(*bad)

    def test_prevalence_point_matches_pooled_all_photo_values(self):
        from fractions import Fraction as F
        from collection import strata as st
        n_k, acc_k, cor_k, n_g, acc_g, n_o, acc_o = 200, 150, 145, 40, 6, 8, 1
        q, a_u = st.unfamiliar_acceptance(acc_g, n_g, acc_o, n_o)
        pi_hat = F(n_g + n_o, n_k + n_g + n_o)
        cov, sel = st.prevalence_point(pi_hat, F(acc_k, n_k), F(cor_k, n_k), a_u)
        self.assertEqual(cov, F(acc_k + acc_g + acc_o, n_k + n_g + n_o))       # pooled coverage
        self.assertEqual(sel, F(cor_k, acc_k + acc_g + acc_o))                 # unfamiliar accepts are never correct
        self.assertEqual(st.prevalence_point(0, F(0), F(0), None), (F(0), None))   # coverage 0: undefined, not 0
        with self.assertRaises(ValueError):
            st.prevalence_point(F(1, 10), F(1, 2), F(1, 2), None)
        with self.assertRaises(ValueError):
            st.prevalence_point(F(6, 10), F(1, 2), F(1, 2), F(0))

    def test_repository_strata_lists_match_the_approved_mapping_and_are_consistent(self):
        # Approved by the project lead on 2026-12-08: 20 grocery-unfamiliar types + 3 spares, and 3 out-of-domain
        # objects (bok choy and the tape roll were dropped before collection). Any other change fails here.
        import json
        from collection import strata as st
        cfg = json.loads((REPO / "configs" / "collection" / "allowed_values.json").read_text(encoding="utf-8"))
        grocery = ["STRW", "GRAP", "BROC", "CAUL", "CELE", "CORN", "RADI", "LETT", "BUTS", "ACRN", "SPAG", "COCO",
                   "JICA", "TURN", "PARS", "RUTA", "CHAY", "KALE", "CILA", "ARTI", "PERS", "DRAG", "BLUE"]
        ood = ["SHOE", "MUGG", "CHRG"]
        self.assertEqual((cfg["unfamiliar_codes"], cfg["unfamiliar_codes_grocery"],
                          cfg["unfamiliar_codes_out_of_domain"]), (grocery + ood, grocery, ood))
        self.assertEqual(st.strata_problems(cfg), [])
        self.assertFalse(set(cfg["unfamiliar_codes"]) & set(cfg["known_item_codes"]))  # no clash with known codes

    def test_validator_never_modifies_inputs(self):
        path = self.ws.write()
        before = {p: p.read_bytes() for p in self.ws.data_root.rglob("*") if p.is_file()}
        vm.validate(path, self.ws.data_root, self.ws.config_root, fx.IMAGES_DIR)
        after = {p: p.read_bytes() for p in self.ws.data_root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
