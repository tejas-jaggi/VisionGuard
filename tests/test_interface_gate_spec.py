"""Structural self-test for tests/interface_gate.json, the VisionGuard interface-gate specification.

Standard library only. It checks that the public specification is complete, internally consistent
and free of private metadata. It does not run any validator; executing the gate is the job of the
gate runner.

Run:  python -I -m unittest discover -s tests -p "test_interface_gate_spec.py" -v
"""
import json
import re
import unittest
from pathlib import Path

SPEC_PATH = Path(__file__).resolve().parent / "interface_gate.json"

# Independent oracle: the shape of the formal 50-row gate list.
EXPECTED_ROWS = {"Repo": 1, "C1": 20, "C2": 12, "C3": 12, "C4": 5}
EXPECTED_FAULT_IDS = {
    "C1": [f"G1-{i}" for i in range(1, 18)],
    "C2": [f"G2-{i}" for i in range(1, 11)],
    "C3": [f"G3-{i}" for i in range(1, 12)],
    "C4": [f"G4-{i}" for i in range(1, 5)],
}
ASSIGNED_IDS = ["R-1", "C1-CLEAN", "C1-APPROVAL-1", "C1-APPROVAL-2", "C2-CLEAN",
                "C2-PENDING-TA", "C3-CLEAN", "C4-CLEAN"]
C4_STAGES = {"clf": "classifier", "inf": "inference", "rel": "reliability",
             "eval": "evaluation", "col": "collection_export"}
REPO_PATHS = ["x.zip", "data/a.jpg", "team_photos/b.jpg", ".env"]
OUTCOMES = ["pass", "pass_with_warning", "fail", "ignored"]
EXIT_CODE = {"pass": 0, "pass_with_warning": 0, "fail": 1}
OUTCOME_FROM_TEXT = {"Pass": "pass", "Fail": "fail", "Pass **with warning**": "pass_with_warning"}
CASES = {"R-1": 4, "G2-1": 2, "G3-6": 2, "C4-CLEAN": 5}
EXECUTABLE_CASES = 50 - len(CASES) + sum(CASES.values())          # 59

COMMON_KEYS = {"id", "id_origin", "row", "contract", "kind", "input_type", "fixture",
               "expected_text", "catching_check", "expected"}
ALLOWED_KEYS = {
    "repo_ignore": (COMMON_KEYS, {"cases", "proposed"}),
    "clean": (COMMON_KEYS | {"validator"}, {"cases", "proposed"}),
    "positive": (COMMON_KEYS | {"validator"}, {"warning", "proposed"}),
    "fault": (COMMON_KEYS | {"validator", "proposed"}, {"cases"}),
}
PROPOSED_ONLY_KEYS = {"check_ids", "base", "note", "warning_check_ids", "diagnostics",
                      "diagnostic_check", "single_mutation", "fixture_location", "r1_git_invocation",
                      "fixture_constraint"}
PRIVATE_KEYS = {"source", "source_line", "requirement_lines", "document", "document_lines",
                "first_line", "last_line", "sha256", "crosswalk"}
PRIVATE_TEXT = [r"(?i)workstreams", r"(?i)handoffs", r"(?i)bible", r"v0\.\d", "§",
                r"\bFZ-\d", r"\bPV-\d",
                r"(?i)claude", r"(?i)planning", r"(?i)\bstage [abc]\b", r"\bD1c\b", r"\bA3\b",
                r"[A-Za-z]:\\", r"/Users/", r"/home/", r"@[A-Za-z0-9-]+\."]
CHECK_ID = re.compile(r"^C[1-4]\.[a-z0-9_]+$")
ENTRY_ID = re.compile(r"^(R-1|C[1-4]-[A-Z0-9]+(-[A-Z0-9]+)*|G[1-4]-\d{1,2})$")
PENDING_SOURCE = "**[Pending TA]**: not for final results until approved"


def walk(node, path=()):
    """Yield (path, key, value) for every key in nested dicts/lists."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield path, k, v
            yield from walk(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, path + (i,))


def strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from strings(v)


def runnable_cases(entry):
    """The executable cases of an entry: its cases, or the entry itself."""
    return entry.get("cases") or [entry]


class InterfaceGateSpecTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.raw = SPEC_PATH.read_bytes()
        cls.spec = json.loads(cls.raw.decode("utf-8"))
        cls.entries = cls.spec["entries"]
        cls.by_id = {e["id"]: e for e in cls.entries}

    # --- file format -------------------------------------------------------------------------
    def test_file_is_utf8_with_lf_line_endings(self):
        self.raw.decode("utf-8")
        self.assertNotIn(b"\r", self.raw)
        self.assertTrue(self.raw.endswith(b"\n"))

    # --- the 50 formal rows ------------------------------------------------------------------
    def test_exactly_50_entries_in_original_order(self):
        self.assertEqual(len(self.entries), 50)
        self.assertEqual([e["row"] for e in self.entries], list(range(1, 51)))

    def test_rows_per_contract(self):
        counts = {}
        for e in self.entries:
            counts[e["contract"]] = counts.get(e["contract"], 0) + 1
        self.assertEqual(counts, EXPECTED_ROWS)

    def test_counts_block_matches_entries(self):
        c = self.spec["counts"]
        self.assertEqual(c["entries"], len(self.entries))
        self.assertEqual(c["by_contract"], EXPECTED_ROWS)
        self.assertEqual(c["c4_clean_subtests"], len(self.by_id["C4-CLEAN"]["cases"]))
        self.assertEqual(c["executable_cases"], sum(len(runnable_cases(e)) for e in self.entries))
        self.assertEqual(c["executable_cases"], EXECUTABLE_CASES)

    def test_identifiers_are_unique_and_well_formed(self):
        seen = set()
        for e in self.entries:
            self.assertRegex(e["id"], ENTRY_ID)
            for i in [e["id"]] + [c["id"] for c in e.get("cases", [])]:
                self.assertNotIn(i, seen, f"duplicate identifier {i}")
                seen.add(i)
            for c in e.get("cases", []):
                self.assertTrue(c["id"].startswith(e["id"] + "."), c["id"])

    def test_every_planted_fault_appears_once_in_its_contract(self):
        for contract, ids in EXPECTED_FAULT_IDS.items():
            got = [e["id"] for e in self.entries if e["kind"] == "fault" and e["contract"] == contract]
            self.assertEqual(sorted(got), sorted(ids), contract)
        for e in self.entries:
            if e["kind"] == "fault":
                self.assertEqual(e["id_origin"], "gate_list")
                self.assertTrue(e["fixture"].startswith(e["id"] + " "), e["id"])
            else:
                self.assertEqual(e["id_origin"], "assigned", e["id"])
        self.assertEqual([e["id"] for e in self.entries if e["kind"] != "fault"], ASSIGNED_IDS)

    def test_entries_use_only_declared_keys(self):
        for e in self.entries:
            required, optional = ALLOWED_KEYS[e["kind"]]
            keys = set(e)
            self.assertTrue(required <= keys, f"{e['id']} missing {required - keys}")
            self.assertTrue(keys <= required | optional, f"{e['id']} undeclared {keys - required - optional}")

    def test_every_entry_has_descriptive_text(self):
        for e in self.entries:
            for field in ("fixture", "expected_text", "catching_check"):
                self.assertTrue(e[field].strip(), f"{e['id']} {field}")
            if e["kind"] == "fault":
                self.assertTrue(e["catching_check"].strip(" —"), e["id"])

    # --- outcomes ----------------------------------------------------------------------------
    def test_outcome_vocabulary_includes_ignored(self):
        self.assertEqual(self.spec["outcomes"], OUTCOMES)
        for e in self.entries:
            for case in [e] + e.get("cases", []):
                if "expected" in case:
                    self.assertIn(case["expected"]["outcome"], OUTCOMES, case["id"])

    def test_ignored_outcome_is_used_only_by_r1(self):
        for e in self.entries:
            for case in [e] + e.get("cases", []):
                if case.get("expected", {}).get("outcome") == "ignored":
                    self.assertTrue(case["id"] == "R-1" or case["id"].startswith("R-1."), case["id"])

    def test_validator_entries_have_explicit_outcome_and_exit_code(self):
        for e in self.entries:
            if e["kind"] == "repo_ignore":
                continue
            exp = e["expected"]
            self.assertEqual(exp["outcome"], OUTCOME_FROM_TEXT[e["expected_text"]], e["id"])
            self.assertEqual(exp["exit_code"], EXIT_CODE[exp["outcome"]], e["id"])
            self.assertEqual(e["kind"] == "fault", exp["outcome"] == "fail", e["id"])
            for c in e.get("cases", []):
                self.assertEqual(c["expected"], exp, c["id"])

    def test_formal_rules_are_limited_to_the_gate_definition(self):
        r = self.spec["rules"]
        self.assertEqual(r["pass"], {"exit_code": 0})
        self.assertEqual(r["fail"], {"exit_code": 1, "message_must_name_fault": True})
        self.assertEqual(r["pass_with_warning"], {"exit_code": 0, "warning_required": True})
        self.assertIn("ignored", r["ignored"])
        self.assertEqual(set(r), {"inputs", "pass", "fail", "pass_with_warning", "ignored",
                                  "gate_passes_when", "out_of_scope"})

    # --- R-1: repository ignore check --------------------------------------------------------
    def test_r1_is_modelled_as_a_repository_ignore_check(self):
        r = self.by_id["R-1"]
        self.assertEqual([e["id"] for e in self.entries if e["kind"] == "repo_ignore"], ["R-1"])
        self.assertEqual((r["kind"], r["input_type"], r["contract"]), ("repo_ignore", "sample_paths", "Repo"))
        self.assertNotIn("validator", r)
        self.assertEqual(r["expected"]["outcome"], "ignored")
        self.assertEqual(r["expected"]["tool"], "git check-ignore")
        self.assertNotIn("exit_code", r["expected"])
        self.assertEqual([c["path"] for c in r["cases"]], REPO_PATHS)
        for c in r["cases"]:
            self.assertEqual(c["expected"], {"outcome": "ignored"}, c["id"])
        for e in self.entries:
            if e["id"] != "R-1":
                self.assertEqual(e["input_type"], "fixture_directory", e["id"])
        # Proposed runner convention: one non-quiet run per path that must report the path.
        inv = self.spec["proposed_conventions"]["r1_git_invocation"]
        self.assertIsInstance(inv, dict, "r1_git_invocation must be a structured convention")
        self.assertEqual(inv["command"], ["git", "check-ignore", "--", "<path>"])
        self.assertFalse({"-q", "--quiet"} & set(inv["command"]), "quiet mode suppresses the report")
        self.assertIs(inv["one_invocation_per_path"], True)
        self.assertEqual(inv["case_passes_when"], {"exit_code": 0, "stdout_lines": ["<path>"]})
        fails = " ".join(inv["case_fails_when"])
        for needed in ("exit code 1", "any other non-zero exit code", "128", "stdout missing", "not exactly"):
            self.assertIn(needed, fails)
        self.assertIs(inv["r1_fails_if_any_case_fails"], True)

    def test_r1_without_include_git_is_manual_and_never_passes(self):
        run = self.spec["runner"]
        self.assertEqual(run["include_git_flag"], "--include-git")
        self.assertEqual(run["r1_without_flag"], "MANUAL_NOT_RUN")
        self.assertIs(run["r1_without_flag_counts_as_passed"], False)

    # --- compound faults ---------------------------------------------------------------------
    def test_compound_faults_are_independent_cases(self):
        wanted = {"G2-1": [("G2-1.a", "1.2"), ("G2-1.b", "empty")],
                  "G3-6": [("G3-6.a", "truncated"), ("G3-6.b", "PNG")]}
        for eid, cases in wanted.items():
            got = self.by_id[eid]["cases"]
            self.assertEqual([c["id"] for c in got], [cid for cid, _ in cases], eid)
            for c, (_, word) in zip(got, cases):
                self.assertIn(word, c["description"], c["id"])
                self.assertEqual(c["expected"], {"outcome": "fail", "exit_code": 1}, c["id"])

    def test_only_expected_entries_have_cases(self):
        self.assertEqual({e["id"]: len(e["cases"]) for e in self.entries if "cases" in e}, CASES)

    # --- clean C4 subtests and the warning case ---------------------------------------------
    def test_c4_clean_has_one_subtest_per_stage(self):
        cases = self.by_id["C4-CLEAN"]["cases"]
        self.assertEqual({c["code"]: c["stage"] for c in cases}, C4_STAGES)
        self.assertEqual([c["id"] for c in cases], [f"C4-CLEAN.{k}" for k in C4_STAGES])
        for c in cases:
            self.assertEqual(c["expected"], {"outcome": "pass", "exit_code": 0}, c["id"])

    def test_warning_source_text_is_kept_separate_from_required_text(self):
        warned = [e for e in self.entries if e["expected"]["outcome"] == "pass_with_warning"]
        self.assertEqual([e["id"] for e in warned], ["C2-PENDING-TA"])
        w = warned[0]["warning"]
        self.assertEqual(w["source_text"], PENDING_SOURCE)
        self.assertEqual(w["required_text"], PENDING_SOURCE.replace("**", ""))
        self.assertNotIn("*", w["required_text"])

    # --- validators and proposed fields ------------------------------------------------------
    def test_validators_are_declared(self):
        validators = self.spec["validators"]
        self.assertEqual(set(validators), {"C1", "C2", "C3", "C4"})
        for name, v in validators.items():
            self.assertTrue(v["inputs"] and all(isinstance(i, str) and i for i in v["inputs"]), name)
        for e in self.entries:
            if e["kind"] != "repo_ignore":
                self.assertEqual(e["validator"], e["contract"], e["id"])

    def test_proposed_fields_appear_only_inside_proposed_blocks(self):
        for path, key, _ in walk(self.spec):
            if key in PROPOSED_ONLY_KEYS:
                self.assertTrue({"proposed", "proposed_conventions"} & set(path),
                                f"{key} outside a proposed block at {path}")
        self.assertTrue(self.spec["proposed_conventions"]["status"].startswith("proposed"))

    def test_faults_carry_proposed_diagnostic_ids_and_bases(self):
        bases = {e["id"]: e for e in self.entries if e["kind"] in ("clean", "positive")}
        for e in self.entries:
            if e["kind"] != "fault":
                continue
            prop = e["proposed"]
            self.assertTrue(prop["check_ids"], e["id"])
            for cid in prop["check_ids"]:
                self.assertRegex(cid, CHECK_ID)
                self.assertTrue(cid.startswith(e["contract"] + "."), e["id"])
            base_id = prop["base"].split(".")[0]
            self.assertIn(base_id, bases, e["id"])
            self.assertEqual(bases[base_id]["contract"], e["contract"], e["id"])

    def test_passing_entries_expect_no_errors(self):
        for e in self.entries:
            if e["kind"] in ("clean", "positive"):
                self.assertEqual(e.get("proposed", {}).get("check_ids", []), [], e["id"])

    # --- public/private separation -----------------------------------------------------------
    def test_no_private_metadata_keys(self):
        for path, key, _ in walk(self.spec):
            self.assertNotIn(key, PRIVATE_KEYS, f"private key {key} at {path}")

    def test_no_private_text_paths_or_personal_data(self):
        for s in strings(self.spec):
            for pattern in PRIVATE_TEXT:
                self.assertIsNone(re.search(pattern, s), f"{pattern!r} found in {s!r}")


if __name__ == "__main__":
    unittest.main()
