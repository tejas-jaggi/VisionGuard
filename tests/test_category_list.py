"""Tests for the draft category list and the provisional allowed-value configs."""
import csv
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from foundation import common as cm                    # noqa: E402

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
        self.assertEqual(col["unfamiliar_codes"], [])                         # not decided: left empty
        self.assertEqual(col["condition_codes"], ["PLN", "CLT", "HND", "BAG"])  # documented, still provisional
        self.assertEqual(rel["reliability_train_sources"], ["none", "gsd_test", "crossfit_gsd_train"])
        self.assertEqual(rel["pending_ta_sources"], ["gsd_test"])


if __name__ == "__main__":
    unittest.main()
