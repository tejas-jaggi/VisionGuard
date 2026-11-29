"""End-to-end tests: synthetic fixtures + the four validators + the gate runner.

Fixtures are generated into a temporary folder (never inside the repository). Git is never run:
R-1 must come back as MANUAL_NOT_RUN."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
import run_gate                                       # noqa: E402

SPEC = json.loads((REPO / "tests" / "interface_gate.json").read_text(encoding="utf-8"))


def tree_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def generate(out):
    p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "fixtures" / "make_fixtures.py"), "--out", str(out)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stdout + p.stderr)


class GateFixturesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "fixtures"
        generate(cls.root)
        cls.index = json.loads((cls.root / "fixtures_index.json").read_text(encoding="utf-8"))
        cls.results = run_gate.evaluate(SPEC, cls.root, include_git=False)
        cls.by_case = {r["case_id"]: r for r in cls.results}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_generator_refuses_existing_output_folder(self):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "fixtures" / "make_fixtures.py"), "--out", str(self.root)],
                           capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("already exists", p.stdout + p.stderr)

    def test_generator_refuses_output_inside_repository(self):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "fixtures" / "make_fixtures.py"), "--out", str(REPO / "fixtures" / "generated")],
                           capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("inside the repository", p.stdout + p.stderr)
        self.assertFalse((REPO / "fixtures" / "generated").exists())

    def test_fixtures_are_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            again = Path(d) / "fixtures"
            generate(again)
            self.assertEqual(tree_hashes(self.root), tree_hashes(again))

    def test_every_validator_case_has_a_fixture(self):
        expected = {c["id"] for e in SPEC["entries"] if e["kind"] != "repo_ignore" for c in (e.get("cases") or [e])}
        self.assertEqual(set(self.index["cases"]), expected)
        self.assertEqual(len(expected), 55)                  # 59 executable cases minus R-1's four paths
        for cid in expected:
            self.assertTrue((self.root / cid / "invoke.json").is_file(), cid)

    def test_each_fault_changes_only_its_declared_files(self):
        for cid, info in self.index["cases"].items():
            if info["base"] is None:
                continue
            base, case = tree_hashes(self.root / info["base"]), tree_hashes(self.root / cid)
            changed = sorted(k for k in set(base) | set(case) if base.get(k) != case.get(k) and k != "invoke.json")
            self.assertTrue(changed, cid)
            self.assertEqual(changed, sorted(info["changed_files"]), cid)

    def test_g2_8_fixture_uses_crossfit_source(self):
        import csv
        scores = next(f for f in self.index["cases"]["G2-8"]["changed_files"] if f.endswith("reliability_scores.csv"))
        with open(self.root / "G2-8" / scores, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        sources = {r["reliability_train_source"] for r in rows}
        self.assertNotIn("gsd_test", sources)            # no pending-TA warning can be triggered
        self.assertTrue(any(r["method"] == "baseline" and r["reliability_train_source"] == "crossfit_gsd_train" for r in rows))

    def test_every_validator_case_behaves_as_stated(self):
        bad = {r["case_id"]: r["detail"] for r in self.results if r["status"] not in ("PASS", "MANUAL_NOT_RUN")}
        self.assertEqual(bad, {})
        self.assertEqual(sum(r["status"] == "PASS" for r in self.results), 55)

    def test_all_42_faults_fail_naming_their_rule(self):
        faults = [e for e in SPEC["entries"] if e["kind"] == "fault"]
        self.assertEqual(len(faults), 42)
        for e in faults:
            for c in e.get("cases") or [e]:
                r = self.by_case[c["id"]]
                self.assertEqual(r["exit_code"], 1, c["id"])
                self.assertTrue(set(e["proposed"]["check_ids"]) <= set(r["error_ids"]), (c["id"], r["error_ids"]))

    def test_faults_trip_only_their_intended_rule(self):
        # Internal quality check (single-cause fixtures); not a formal gate requirement.
        for e in SPEC["entries"]:
            if e["kind"] == "fault":
                for c in e.get("cases") or [e]:
                    self.assertEqual(sorted(set(self.by_case[c["id"]]["error_ids"])), sorted(e["proposed"]["check_ids"]), c["id"])

    def test_clean_positive_and_c4_cases_pass(self):
        for cid in ["C1-CLEAN", "C1-APPROVAL-1", "C1-APPROVAL-2", "C2-CLEAN", "C2-PENDING-TA", "C3-CLEAN",
                    "C4-CLEAN.clf", "C4-CLEAN.inf", "C4-CLEAN.rel", "C4-CLEAN.eval", "C4-CLEAN.col"]:
            r = self.by_case[cid]
            self.assertEqual((r["status"], r["exit_code"], r["error_ids"]), ("PASS", 0, []), cid)

    def test_pending_ta_case_warns_with_required_text(self):
        r = self.by_case["C2-PENDING-TA"]
        self.assertIn("C2.pending_ta_source", r["warn_ids"])
        self.assertIn("[Pending TA]: not for final results until approved", r["output"])

    def test_r1_is_manual_and_gate_not_passed_without_git(self):
        for path_case in ("R-1.a", "R-1.b", "R-1.c", "R-1.d"):
            self.assertEqual(self.by_case[path_case]["status"], "MANUAL_NOT_RUN")
        self.assertEqual(run_gate.overall(self.results), "NOT_PASSED_R1_MANUAL")


if __name__ == "__main__":
    unittest.main()
