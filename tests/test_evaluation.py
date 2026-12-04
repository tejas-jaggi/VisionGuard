"""Tests for the evaluation stage (src/evaluation/). Synthetic data and hand-computed toy examples only.

ScaffoldTest checks the package, its run config and its command-line entry point, and pins the values the team
agreed for the evaluation method. AcceptanceTest holds the tests of the stage's acceptance criteria; each stays
skipped until the code it tests exists. Tests still marked "write this test" fail if their skip is removed first."""
import importlib
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from evaluation import comparisons, data, metrics, prevalence, reporting, thresholds   # noqa: E402

CONFIG = REPO / "configs" / "evaluation" / "evaluation-v1.json"
RELIABILITY_CONFIG = REPO / "configs" / "reliability" / "reliability-v1.json"
MODULES = ("data", "metrics", "thresholds", "comparisons", "prevalence", "reporting", "figures", "run_evaluation")
pending = unittest.skip("not implemented yet")

OK, ERR = False, True          # is the classifier's prediction wrong?

# The threshold rule's worked examples: known team_dev photos as (score, wrong?), and the expected record.
WORKED_EXAMPLES = {
    "A_main": dict(
        photos=[(.99, OK), (.95, OK), (.93, OK), (.90, OK), (.88, OK), (.85, OK), (.80, OK), (.75, OK),
                (.60, ERR), (.40, ERR)],
        tau=0.75, n=10, accepted=8, errors=0, branch="main"),
    "B_fallback_1": dict(
        photos=[(.99, OK), (.95, OK), (.90, ERR), (.85, OK), (.80, OK), (.70, OK), (.60, OK), (.50, ERR),
                (.40, OK), (.30, ERR)],
        tau=0.95, n=10, accepted=2, errors=0, branch="fallback_1"),
    "C_fallback_2": dict(
        photos=[(.99, ERR), (.90, OK), (.85, OK), (.80, OK), (.75, OK), (.70, OK), (.65, OK), (.60, OK),
                (.55, OK), (.50, OK)],
        tau=math.inf, n=10, accepted=0, errors=0, branch="fallback_2_accept_none"),
    "D_ties": dict(
        photos=[(.9, OK), (.8, OK), (.8, OK), (.8, ERR), (.2, OK)],
        tau=0.9, n=5, accepted=1, errors=0, branch="fallback_1"),
}


class ScaffoldTest(unittest.TestCase):

    def test_every_module_imports_without_optional_dependencies(self):
        for name in MODULES:
            with self.subTest(module=name):
                importlib.import_module(f"evaluation.{name}")

    def test_agreed_method_values_are_unchanged(self):
        """Fixed by the team's agreed evaluation method: change them only with team approval."""
        self.assertEqual(thresholds.COVERAGE_TARGET, (4, 5))
        self.assertEqual(thresholds.RISK_TARGET, (1, 20))
        self.assertEqual(thresholds.BRANCHES, ("main", "fallback_1", "fallback_2_accept_none"))
        self.assertEqual((comparisons.N_BOOTSTRAP, comparisons.CI_LEVEL), (10_000, 0.95))
        self.assertEqual(comparisons.INTERVAL_INCLUDES_ZERO, "the interval includes 0")
        self.assertEqual(prevalence.PI_RANGE, (0.0, 0.5))

    def test_results_package_uses_the_requested_file_names_and_wording(self):
        self.assertIn("not an estimate of real-world prevalence", reporting.PREVALENCE_CAPTION_NOTE)
        self.assertEqual(reporting.MATCHED_COVERAGE_LABEL,
                         "secondary analytical comparison, not an independently selected deployment operating point")
        self.assertEqual(reporting.RESULT_FILES, {
            "R1": ("fig_risk_coverage_known.png",),
            "R2": ("table_aurc.csv",),
            "R3": ("table_auroc.csv",),
            "R4": ("table_thresholds.csv",),
            "R5": ("table_literal_target.csv",),
            "R6": ("fig_prevalence_sensitivity.png", "table_prevalence_sensitivity.csv"),
            "R7": ("table_matched_coverage.csv",),
            "R8": ("table_label_kind_changes.csv",),
        })

    def test_no_hypothesis_test_is_provided(self):
        """No p-value, permutation test or multiple-testing correction exists until the team agrees on a test."""
        for name in MODULES:
            module = importlib.import_module(f"evaluation.{name}")
            for attr in dir(module):
                with self.subTest(module=name, attr=attr):
                    self.assertNotRegex(attr.lower(), r"perm|holm|p_?value|alpha")
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(set(cfg["seeds"]), {"bootstrap", "prevalence_bands"})

    def test_primary_comparisons_match_the_reliability_run_configurations(self):
        cfg = json.loads(RELIABILITY_CONFIG.read_text(encoding="utf-8"))
        by_id = {m["method_config_id"]: (m["method"], m.get("inputs")) for m in cfg["methods"]}
        got = [(by_id.get(a), by_id.get(b)) for a, b in comparisons.PRIMARY_COMPARISONS]
        self.assertEqual(got, [(("lr", "scores+features"), ("baseline", None)),
                               (("mlp", "scores+features"), ("baseline", None)),
                               (("lr", "scores+features"), ("lr", "scores"))])

    def test_config_maps_each_unfamiliar_group(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(set(cfg["unfamiliar_strata"]), set(data.STRATA) - {"known"})

    def test_entry_point_shows_its_usage(self):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "src" / "evaluation" / "run_evaluation.py"),
                            "--help"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--reliability-run", p.stdout)


class AcceptanceTest(unittest.TestCase):
    """The evaluation stage's acceptance criteria."""

    def check_worked_example(self, name):
        ex = WORKED_EXAMPLES[name]
        scores = [s for s, _ in ex["photos"]]
        wrong = [w for _, w in ex["photos"]]
        rec = thresholds.select_threshold("lr", "lr-scores-features-v1", scores, wrong)
        self.assertEqual((rec.tau, rec.n, rec.accepted, rec.errors, rec.branch),
                         (ex["tau"], ex["n"], ex["accepted"], ex["errors"], ex["branch"]))
        return rec

    @pending
    def test_toy_cases_match_hand_computed_metrics(self):
        """A 10-row example with a tie group matches hand-computed coverage, risk, curve, AURC and AUROC, and
        the AURC hand check holds: scores [0.9, 0.9, 0.8, 0.7], errors [no, yes, no, yes] -> 0.4583."""
        self.fail("write this test")

    @pending
    def test_threshold_worked_example_a_main_branch(self):
        """tau=0.80 gives A=7 (5*7 < 4*10); tau=0.75 gives A=8, E=0, exactly 80% coverage: main branch."""
        self.check_worked_example("A_main")

    @pending
    def test_threshold_worked_example_b_fallback_1(self):
        """Every tau with A >= 8 has 20*E > A; risk passes only at 0.99 and 0.95, so the lowest, 0.95."""
        self.check_worked_example("B_fallback_1")

    @pending
    def test_threshold_worked_example_c_fallback_2_accepts_none(self):
        """Every non-empty accept set contains the wrong top photo: accept none. Applied to final photos, nothing
        is accepted, coverage is 0 and risk is undefined (NaN), never 0."""
        rec = self.check_worked_example("C_fallback_2")
        self.assertEqual(rec.tau, thresholds.ACCEPT_NONE)
        final_scores = [1.0, 0.99, 0.5]
        accepted = list(thresholds.apply_threshold(rec.tau, final_scores))
        self.assertEqual(accepted, [False, False, False])
        self.assertEqual(metrics.coverage(0, len(final_scores)), 0)
        self.assertTrue(math.isnan(metrics.selective_risk(0, 0)))

    @pending
    def test_threshold_worked_example_d_tie_group_is_never_split(self):
        """tau=0.8 accepts the whole 0.8 group (A=4, E=1) and fails; tau=0.9 (A=1, E=0) is fallback 1."""
        self.check_worked_example("D_ties")
        scores = [s for s, _ in WORKED_EXAMPLES["D_ties"]["photos"]]
        self.assertEqual(list(thresholds.apply_threshold(0.8, scores)), [True, True, True, True, False])

    @pending
    def test_bootstrap_keeps_items_together_and_is_reproducible(self):
        """All photos of a physical_item_id move together, every configuration uses the same resample, both AURCs
        are recomputed in full, a fixed seed reproduces every interval, and a resample with no errors is kept
        (both AURCs 0) and counted, as are resamples with undefined AUROC."""
        self.fail("write this test")

    @pending
    def test_aurc_is_unchanged_when_scores_are_replaced_by_mid_ranks(self):
        self.fail("write this test")

    @pending
    def test_team_final_rows_are_never_read_during_threshold_selection(self):
        self.fail("write this test")

    @pending
    def test_groups_and_label_kind_changes_are_reported_separately(self):
        """Known, grocery-unfamiliar and out-of-domain results are separate, each with its counts, all-photo rows
        appear only alongside them, and every photo whose label_kind differs from label_kind_at_collection is
        listed."""
        self.fail("write this test")

    @pending
    def test_prevalence_curve_equals_the_pooled_values_at_the_actual_composition(self):
        self.fail("write this test")

    @pending
    def test_prevalence_curve_handles_empty_unfamiliar_groups(self):
        """With one unfamiliar group empty, A_U is the other group's rate; with none, the curve stops at pi = 0."""
        self.fail("write this test")

    @pending
    def test_results_package_has_the_requested_files_and_a_valid_manifest(self):
        """Every file in RESULT_FILES is written and records the run IDs; the manifest passes validate_c4."""
        self.fail("write this test")


if __name__ == "__main__":
    unittest.main()
