"""Tests for the draft category list and the provisional allowed-value configs."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "validators"))
from foundation import common as cm                    # noqa: E402
import validate_c2                                     # noqa: E402

# The 37 candidate categories in their documented order, with GroceryStoreDataset class IDs
# (verified against the dataset's classes.csv).
K37 = [("Golden-Delicious", 0), ("Granny-Smith", 1), ("Pink-Lady", 2), ("Red-Delicious", 3), ("Royal-Gala", 4),
       ("Avocado", 5), ("Banana", 6), ("Kiwi", 7), ("Lemon", 8), ("Lime", 9), ("Mango", 10), ("Orange", 16),
       ("Pineapple", 23), ("Pomegranate", 25), ("Red-Grapefruit", 26), ("Anjou", 20), ("Cantaloupe", 11),
       ("Honeydew-Melon", 13), ("Aubergine", 60), ("Cabbage", 61), ("Carrots", 62), ("Cucumber", 63), ("Garlic", 64),
       ("Ginger", 65), ("Leek", 66), ("Brown-Cap-Mushroom", 67), ("Yellow-Onion", 68), ("Green-Bell-Pepper", 69),
       ("Orange-Bell-Pepper", 70), ("Red-Bell-Pepper", 71), ("Yellow-Bell-Pepper", 72), ("Sweet-Potato", 75),
       ("Zucchini", 80), ("Red-Beet", 76), ("Regular-Tomato", 78), ("Vine-Tomato", 79), ("Asparagus", 59)]
PATH = REPO / "configs" / "categories" / "K37-draft.csv"


class CategoryListTest(unittest.TestCase):
    def test_k37_draft_has_the_37_candidates_in_documented_order(self):
        raw = PATH.read_bytes()
        self.assertNotIn(b"\r", raw)
        rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
        self.assertEqual(list(rows[0]), ["class_name", "gsd_class_id"])
        self.assertEqual([(r["class_name"], int(r["gsd_class_id"])) for r in rows], K37)

    def test_k37_draft_loads_through_the_validator_helper(self):
        self.assertEqual(cm.load_category_list(REPO, "K37-draft"), [n for n, _ in K37])

    def test_list_is_marked_draft_and_provisional(self):
        self.assertIn("draft", PATH.stem)
        readme = (PATH.parent / "README.md").read_text(encoding="utf-8")
        self.assertIn("provisional", readme.lower())

    def test_provisional_value_configs_do_not_decide_open_values(self):
        col = json.loads((REPO / "configs" / "collection" / "allowed_values.json").read_text(encoding="utf-8"))
        rel = json.loads((REPO / "configs" / "reliability" / "allowed_values.json").read_text(encoding="utf-8"))
        self.assertTrue(col["status"].startswith("provisional"))
        self.assertTrue(rel["status"].startswith("provisional"))
        # Decided 2026-12-08 (A-47, A-48): exactly these 26 codes. Code reads the lists as sets, so order is free;
        # duplicates, missing, extra or substituted codes, or a code in the wrong stratum, all fail.
        grocery = {"STRW", "GRAP", "BROC", "CAUL", "CELE", "CORN", "RADI", "LETT", "BUTS", "ACRN", "SPAG", "COCO",
                   "JICA", "TURN", "PARS", "RUTA", "CHAY", "KALE", "CILA", "ARTI", "PERS", "DRAG", "BLUE"}
        ood = {"SHOE", "MUGG", "CHRG"}
        for key, expected in (("unfamiliar_codes", grocery | ood), ("unfamiliar_codes_grocery", grocery),
                              ("unfamiliar_codes_out_of_domain", ood)):
            self.assertEqual(len(col[key]), len(set(col[key])), key)            # no code listed twice
            self.assertEqual(set(col[key]), expected, key)
        self.assertEqual(col["condition_codes"], ["PLN", "CLT", "HND", "BAG"])  # documented, still provisional
        self.assertEqual(rel["reliability_train_sources"], ["none", "gsd_test", "crossfit_gsd_train"])
        self.assertEqual(rel["pending_ta_sources"], [])      # decided: the TA is informed, approval is not required

    def test_gsd_test_rows_draw_no_pending_ta_warning_with_the_repository_config(self):
        # The C2-PENDING-TA fixture has trained rows with source gsd_test. With its own fixture-only config
        # (gsd_test listed as pending) the validator still warns, so the warning mechanism is intact. With this
        # repository's reliability config the same rows must pass with no error and no pending-TA warning.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixtures"
            p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "fixtures" / "make_fixtures.py"), "--out", str(root)],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            case = root / "C2-PENDING-TA"
            args = json.loads((case / "invoke.json").read_text(encoding="utf-8"))["args"]
            rel_dir = case / args[0]
            data_root = case / args[args.index("--data-root") + 1]
            config_root = case / args[args.index("--config-root") + 1]
            rows = list(csv.DictReader((rel_dir / "reliability_scores.csv").read_text(encoding="utf-8").splitlines()))
            self.assertTrue(any(r["reliability_train_source"] == "gsd_test" and r["method"] in ("lr", "mlp") for r in rows))

            with_fixture_config = validate_c2.validate(rel_dir, data_root, config_root)
            self.assertEqual(with_fixture_config.errors, [])
            self.assertIn("C2.pending_ta_source", [c for c, _ in with_fixture_config.warnings])

            shutil.copyfile(REPO / "configs" / "reliability" / "allowed_values.json",
                            config_root / "configs" / "reliability" / "allowed_values.json")
            with_repo_config = validate_c2.validate(rel_dir, data_root, config_root)
            self.assertEqual(with_repo_config.errors, [])
            self.assertNotIn("C2.pending_ta_source", [c for c, _ in with_repo_config.warnings])


if __name__ == "__main__":
    unittest.main()
