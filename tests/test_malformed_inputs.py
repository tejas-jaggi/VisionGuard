"""Malformed inputs must give a clear validation error and exit 1, never a traceback or a false pass.

Each test copies one clean synthetic fixture case into a temporary folder, damages one input (wrong
JSON types in run_manifest.json, a header-only CSV, non-finite logits), runs the validator command line, and checks:
exit code 1, the expected ERROR [check_id] line, no traceback, and that no input file changed.
Fixtures are generated in a temporary folder (never inside the repository); Git is never run."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from foundation import common as cm                    # noqa: E402

INF = "inf-20261201-110000-a001"
CLF = "clf-20261201-100000-c001"
REL = "rel-20261201-120000-b001"
DEEP_JSON = "[" * 100000 + "]" * 100000


def tree_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


class MalformedManifestTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.fixtures = Path(cls.tmp.name) / "fixtures"
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "fixtures" / "make_fixtures.py"), "--out", str(cls.fixtures)],
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError(p.stdout + p.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_case(self, case, change=None, raw=None, edit=None):
        """Copy `case`, then apply `edit(target)` to the validator's first argument, or change its run manifest:
        `change` (dict of field -> value, or a callable) or `raw` replacement text. Run the validator."""
        work = Path(tempfile.mkdtemp(dir=self.tmp.name)) / case
        shutil.copytree(self.fixtures / case, work)
        inv = json.loads((work / "invoke.json").read_text(encoding="utf-8"))
        target = work / inv["args"][0]
        manifest = target if target.name == "run_manifest.json" else target / "run_manifest.json"
        if edit is not None:
            edit(target)
        elif raw is not None:
            manifest.write_text(raw, encoding="utf-8")
        else:
            m = json.loads(manifest.read_text(encoding="utf-8"))
            m = change(m) if callable(change) else {**m, **change}
            manifest.write_text(json.dumps(m), encoding="utf-8")
        before = tree_hashes(work)
        args = [a if a.startswith("--") else str(work / a) for a in inv["args"]]
        script = REPO / "validators" / f"validate_{inv['validator'].lower()}.py"
        p = subprocess.run([sys.executable, "-I", "-B", str(script), *args], capture_output=True, text=True)
        self.assertEqual(tree_hashes(work), before, "validator modified its inputs")
        return p

    def assert_clean_failure(self, p, check):
        self.assertNotIn("Traceback", p.stderr, p.stderr)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn(f"ERROR [{check}]", p.stdout)
        self.assertIn("RESULT: FAIL", p.stdout)

    # --- contract 4 ------------------------------------------------------------------------------------
    def test_c4_stage_as_list(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", {"stage": ["inference"]}), "C4.stage")

    def test_c4_stage_as_object(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", {"stage": {"inference": 1}}), "C4.stage")

    def test_c4_run_id_as_number(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", {"run_id": 12345}), "C4.run_id_stage")

    def test_c4_run_id_as_list(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", {"run_id": [INF]}), "C4.run_id_stage")

    def test_c4_classifier_run_id_as_number(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", {"classifier_run_id": 7}), "C4.field_type")

    def test_c4_classifier_run_id_as_list(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", {"classifier_run_id": [CLF]}), "C4.field_type")

    def test_c4_scored_inference_run_id_as_object(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.rel", {"scored_inference_run_id": {"id": INF}}), "C4.field_type")

    def test_c4_training_inference_run_ids_with_non_strings(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.rel", {"training_inference_run_ids": [1, None]}), "C4.field_type")

    def test_c4_upstream_run_ids_with_nested_list(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.rel", {"upstream_run_ids": [[INF]]}), "C4.field_type")

    def test_c4_input_path_as_list(self):
        def change(m):
            m["inputs"] = [{"path": ["outputs", "x"], "sha256": "0" * 64}]
            return m
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", change), "C4.field_type")

    def test_c4_output_path_and_sha256_wrong_types(self):
        def change(m):
            m["outputs"] = [{"path": {"a": 1}, "sha256": 5}]
            return m
        self.assert_clean_failure(self.run_case("C4-CLEAN.rel", change), "C4.field_type")

    def test_c4_config_path_as_number_is_named_as_a_type_problem(self):
        p = self.run_case("C4-CLEAN.inf", {"config_path": 7})
        self.assert_clean_failure(p, "C4.relative_paths")
        self.assertIn("must be a string", p.stdout)

    def test_c4_config_path_as_list(self):
        p = self.run_case("C4-CLEAN.inf", {"config_path": ["configs", "x.json"]})
        self.assert_clean_failure(p, "C4.relative_paths")
        self.assertIn("must be a string", p.stdout)

    def test_c4_top_level_list(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", raw="[1, 2]"), "C4.json")

    def test_c4_deeply_nested_json(self):
        self.assert_clean_failure(self.run_case("C4-CLEAN.inf", raw=DEEP_JSON), "C4.json")

    # --- contract 1 ------------------------------------------------------------------------------------
    def test_c1_manifest_top_level_list(self):
        self.assert_clean_failure(self.run_case("C1-CLEAN", raw='["not", "an", "object"]'), "C1.manifest_match")

    def test_c1_manifest_inputs_as_number(self):
        self.assert_clean_failure(self.run_case("C1-CLEAN", {"inputs": 5}), "C1.checkpoint_manifest")

    def test_c1_manifest_label_kind_approvals_as_number(self):
        self.assert_clean_failure(self.run_case("C1-APPROVAL-1", {"label_kind_approvals": 5}), "C1.approval_record")

    def test_c1_manifest_approval_path_as_list(self):
        def change(m):
            m["label_kind_approvals"] = [{"path": ["configs", "approvals"], "sha256": "0" * 64}]
            return m
        self.assert_clean_failure(self.run_case("C1-APPROVAL-1", change), "C1.approval_record")

    def test_c1_deeply_nested_manifest(self):
        self.assert_clean_failure(self.run_case("C1-CLEAN", raw=DEEP_JSON), "C1.manifest_match")

    # --- contract 2 ------------------------------------------------------------------------------------
    def test_c2_manifest_top_level_string(self):
        self.assert_clean_failure(self.run_case("C2-CLEAN", raw='"run manifest"'), "C2.manifest_match")

    def test_c2_manifest_run_id_as_list(self):
        self.assert_clean_failure(self.run_case("C2-CLEAN", {"run_id": [REL]}), "C2.manifest_match")

    def test_c2_manifest_scored_inference_run_id_as_list(self):
        self.assert_clean_failure(self.run_case("C2-CLEAN", {"scored_inference_run_id": [INF]}), "C2.manifest_scored_run")

    def test_c2_deeply_nested_manifest(self):
        self.assert_clean_failure(self.run_case("C2-CLEAN", raw=DEEP_JSON), "C2.manifest_match")

    # --- header-only tables and non-finite arrays ---------------------------------------------------
    @staticmethod
    def header_only(path):
        path.write_bytes(path.read_bytes().split(b"\n", 1)[0] + b"\n")

    def test_c1_header_only_predictions(self):
        self.assert_clean_failure(self.run_case("C1-CLEAN", edit=lambda d: self.header_only(d / "predictions.csv")), "C1.no_rows")

    def test_c2_header_only_scores(self):
        self.assert_clean_failure(self.run_case("C2-CLEAN", edit=lambda d: self.header_only(d / "reliability_scores.csv")), "C2.no_rows")

    def test_c3_header_only_team_images(self):
        self.assert_clean_failure(self.run_case("C3-CLEAN", edit=self.header_only), "C3.no_rows")

    @staticmethod
    def logits_row(d, value):
        a = cm.load_npz(d / "arrays.npz")
        a["logits"][0, 0] = value
        cm.save_npz(d / "arrays.npz", **a)

    def test_c1_nan_logit_fails_top1_check(self):
        self.assert_clean_failure(self.run_case("C1-CLEAN", edit=lambda d: self.logits_row(d, float("nan"))), "C1.top1_softmax")

    def test_c1_infinite_logit_fails_top1_check(self):
        self.assert_clean_failure(self.run_case("C1-CLEAN", edit=lambda d: self.logits_row(d, float("inf"))), "C1.top1_softmax")


if __name__ == "__main__":
    unittest.main()
