"""Tests for the evaluation stage (src/evaluation/). Synthetic data and hand-computed toy examples only.

ScaffoldTest pins the values the team agreed for the evaluation method and checks the run config and entry point.
The other classes test the stage's acceptance criteria and the rules behind them: metrics against hand-computed
answers, the threshold rule's worked examples, the bootstrap, the prevalence curve, the join, and complete
evaluation runs on synthetic reliability runs (tests/synthetic_runs.py)."""
import csv
import dataclasses
import importlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
from foundation import common as cm                                                     # noqa: E402
from evaluation import comparisons, data, metrics, prevalence, reporting, thresholds    # noqa: E402
from evaluation import run_evaluation as rev                                            # noqa: E402
import synthetic_runs as syn                                                            # noqa: E402

CONFIG = REPO / "configs" / "evaluation" / "evaluation-v1.json"
RELIABILITY_CONFIG = REPO / "configs" / "reliability" / "reliability-v1.json"
MODULES = ("data", "metrics", "thresholds", "comparisons", "prevalence", "reporting", "figures", "run_evaluation")
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None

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

# A 10-photo toy with tie groups; expected values computed by hand (see test_toy_cases_match_hand_computed_metrics).
TOY_SCORES = [0.95, 0.90, 0.90, 0.80, 0.70, 0.70, 0.70, 0.50, 0.40, 0.20]
TOY_WRONG = [OK, OK, ERR, OK, OK, ERR, OK, ERR, OK, ERR]


def quiet():
    return io.StringIO()


def read_table(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class EvaluationWorkspace:
    """A synthetic workspace with a scored inference run, a reliability run and an evaluation config."""

    def __init__(self, tmp, eval_config=None, rel_kw=None, **scored_changes):
        self.ws = syn.Workspace(tmp)
        self.train, self.scored = syn.write_standard_runs(self.ws, **scored_changes)
        self.rel = syn.write_reliability_run(self.ws, self.scored, self.train, **(rel_kw or {}))
        self.config = self.ws.write_config(eval_config or syn.evaluation_config(), "synthetic-eval.json",
                                           stage="evaluation")

    def load(self, strata=None):
        return data.load_evaluation_data(self.ws.data_root, self.rel,
                                         strata or syn.evaluation_config()["unfamiliar_strata"], self.ws.config_root)

    def run(self, rel=None, **kw):
        return rev.evaluation_run(rel or self.rel, self.ws.data_root, self.config, self.ws.config_root, out=quiet(),
                                  make_figures=kw.pop("make_figures", HAS_MATPLOTLIB), **syn.RUN_KW, **kw)


# --- agreed values, config, entry point ----------------------------------------------------------------------------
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

    def test_repository_config_refuses_to_run_until_its_values_are_chosen(self):
        problems = rev.config_problems(json.loads(CONFIG.read_text(encoding="utf-8")))
        self.assertTrue(problems)
        self.assertTrue(all("is null (not chosen yet)" in p for p in problems))
        self.assertEqual(rev.config_problems(syn.evaluation_config()), [])

    def test_invalid_configurations_are_refused(self):
        bad = {"seed not an integer": {"seeds": {"bootstrap": 1.5, "prevalence_bands": 0}},
               "no band resamples": {"prevalence_bands": {"n_resamples": 0, "level": 0.95}},
               "band level out of range": {"prevalence_bands": {"n_resamples": 10, "level": 95}},
               "code in both groups": {"unfamiliar_strata": {"grocery_unfamiliar": ["ZZAA"], "out_of_domain": ["ZZAA"]}},
               "malformed code": {"unfamiliar_strata": {"grocery_unfamiliar": ["UNF:ZZAA"], "out_of_domain": []}},
               "missing group": {"unfamiliar_strata": {"grocery_unfamiliar": []}}}
        for what, change in bad.items():
            with self.subTest(what):
                self.assertTrue(rev.config_problems(syn.evaluation_config(**change)))

    def test_entry_point_shows_its_usage(self):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "src" / "evaluation" / "run_evaluation.py"),
                            "--help"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--reliability-run", p.stdout)


# --- C1 metrics --------------------------------------------------------------------------------------------------
class MetricsTest(unittest.TestCase):

    def test_toy_cases_match_hand_computed_metrics(self):
        """Groups, highest score first: .95 (1 photo, 0 errors), .90 (2, 1), .80 (1, 0), .70 (3, 1), .50 (1, 1),
        .40 (1, 0), .20 (1, 1). Cumulative A = 1, 3, 4, 7, 8, 9, 10 and E = 0, 1, 1, 2, 3, 3, 4, so
        AURC = (1/10)(1*0/1 + 2*1/3 + 1*1/4 + 3*2/7 + 1*3/8 + 1*3/9 + 1*4/10) = 807/2800.
        Error-detection AUROC: 6 correct vs 4 wrong photos, 16.5 of 24 pairs ordered correctly (ties 1/2) = 11/16."""
        self.assertAlmostEqual(metrics.aurc([0.9, 0.9, 0.8, 0.7], [OK, ERR, OK, ERR]), 11 / 24, places=12)
        self.assertAlmostEqual(round(metrics.aurc([0.9, 0.9, 0.8, 0.7], [OK, ERR, OK, ERR]), 4), 0.4583)
        curve = metrics.risk_coverage_curve(TOY_SCORES, TOY_WRONG)
        self.assertEqual(curve.tau.tolist(), [0.95, 0.90, 0.80, 0.70, 0.50, 0.40, 0.20])
        self.assertEqual(curve.accepted.tolist(), [1, 3, 4, 7, 8, 9, 10])
        self.assertEqual(curve.errors.tolist(), [0, 1, 1, 2, 3, 3, 4])
        self.assertEqual(metrics.counts_at(0.70, TOY_SCORES, TOY_WRONG), (10, 7, 2))
        self.assertEqual(metrics.coverage(7, 10), 0.7)
        self.assertAlmostEqual(metrics.selective_risk(2, 7), 2 / 7, places=15)
        self.assertAlmostEqual(metrics.selective_accuracy(2, 7), 5 / 7, places=15)
        self.assertAlmostEqual(metrics.aurc(TOY_SCORES, TOY_WRONG), 807 / 2800, places=12)
        self.assertAlmostEqual(metrics.error_detection_auroc(TOY_SCORES, TOY_WRONG), 11 / 16, places=12)

    def test_risk_is_undefined_never_0_when_nothing_is_accepted(self):
        self.assertTrue(math.isnan(metrics.selective_risk(0, 0)))
        self.assertTrue(math.isnan(metrics.selective_accuracy(0, 0)))
        self.assertEqual(metrics.coverage(0, 10), 0)
        self.assertEqual(metrics.counts_at(math.inf, TOY_SCORES, TOY_WRONG), (10, 0, 0))

    def test_auroc_counts_ties_as_half_and_is_undefined_without_both_classes(self):
        self.assertEqual(metrics.auroc([0.5, 0.5, 0.5, 0.5], [True, False, True, False]), 0.5)
        self.assertEqual(metrics.auroc([0.9, 0.1], [True, False]), 1.0)
        self.assertTrue(math.isnan(metrics.auroc([0.9, 0.1], [True, True])))
        self.assertTrue(math.isnan(metrics.error_detection_auroc([0.9, 0.1], [OK, OK])))

    def test_aurc_is_unchanged_when_scores_are_replaced_by_mid_ranks(self):
        rng = np.random.default_rng(3)
        for trial in range(20):
            scores = rng.integers(0, 12, 60) / 11.0              # many ties
            wrong = rng.random(60) < 0.3
            with self.subTest(trial=trial):
                self.assertEqual(metrics.aurc(scores, wrong), metrics.aurc(metrics.mid_ranks(scores), wrong))
                self.assertEqual(metrics.aurc(scores, wrong), metrics.aurc(scores ** 3 + 2.0, wrong))
        self.assertEqual(metrics.mid_ranks([0.3, 0.1, 0.3, 0.2]).tolist(), [3.5, 1.0, 3.5, 2.0])

    def test_resampled_aurc_equals_aurc_on_the_photos_repeated_by_their_weights(self):
        rng = np.random.default_rng(4)
        scores, wrong = rng.integers(0, 8, 40) / 7.0, rng.random(40) < 0.35
        weights = rng.integers(0, 3, (25, 40))
        weights[0] = 0                                          # an empty resample
        weights[1] = np.where(wrong, 0, weights[1])             # a resample with no errors
        got = metrics.aurc_resampled(scores, wrong, weights)
        self.assertTrue(math.isnan(got[0]))
        self.assertEqual(got[1], 0.0)
        for r in range(1, 25):
            want = metrics.aurc(np.repeat(scores, weights[r]), np.repeat(wrong, weights[r]))
            self.assertAlmostEqual(got[r], want, places=12)


# --- C2 threshold rule ---------------------------------------------------------------------------------------------
class ThresholdTest(unittest.TestCase):

    def check_worked_example(self, name):
        ex = WORKED_EXAMPLES[name]
        scores = [s for s, _ in ex["photos"]]
        wrong = [w for _, w in ex["photos"]]
        rec = thresholds.select_threshold("lr", "lr-scores-features-v1", scores, wrong)
        self.assertEqual((rec.tau, rec.n, rec.accepted, rec.errors, rec.branch),
                         (ex["tau"], ex["n"], ex["accepted"], ex["errors"], ex["branch"]))
        return rec

    def test_threshold_worked_example_a_main_branch(self):
        """tau=0.80 gives A=7 (5*7 < 4*10); tau=0.75 gives A=8, E=0, exactly 80% coverage: main branch."""
        self.check_worked_example("A_main")

    def test_threshold_worked_example_b_fallback_1(self):
        """Every tau with A >= 8 has 20*E > A; risk passes only at 0.99 and 0.95, so the lowest, 0.95."""
        self.check_worked_example("B_fallback_1")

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
        self.assertEqual(reporting.tau_text(rec.tau), "inf")

    def test_threshold_worked_example_d_tie_group_is_never_split(self):
        """tau=0.8 accepts the whole 0.8 group (A=4, E=1) and fails; tau=0.9 (A=1, E=0) is fallback 1."""
        self.check_worked_example("D_ties")
        scores = [s for s, _ in WORKED_EXAMPLES["D_ties"]["photos"]]
        self.assertEqual(list(thresholds.apply_threshold(0.8, scores)), [True, True, True, True, False])

    def test_integer_tests_hold_exactly_at_their_boundaries(self):
        self.assertTrue(thresholds.coverage_ok(8, 10))
        self.assertFalse(thresholds.coverage_ok(7, 10))
        self.assertTrue(thresholds.coverage_ok(4, 5))
        self.assertTrue(thresholds.risk_ok(1, 20))
        self.assertFalse(thresholds.risk_ok(1, 19))
        self.assertTrue(thresholds.risk_ok(0, 1))
        self.assertFalse(thresholds.risk_ok(0, 0))

    def test_no_known_development_photos_is_refused(self):
        with self.assertRaises(ValueError):
            thresholds.select_threshold("lr", "lr-scores-features-v1", [], [])

    def test_matched_coverage_takes_the_highest_tau_with_80_percent_and_keeps_ties_whole(self):
        scores = [.9, .8, .7, .6, .5, .4, .4, .4, .4, .2]
        wrong = [OK, OK, ERR, OK, OK, OK, ERR, OK, OK, OK]
        m = thresholds.matched_coverage_threshold(scores, wrong)
        self.assertEqual((m.tau, m.n, m.accepted, m.errors), (0.4, 10, 9, 2))      # 9/10: the 0.4 group is whole
        m = thresholds.matched_coverage_threshold([.9, .8, .7, .6, .5, .4, .3, .25, .2, .1], [OK] * 10)
        self.assertEqual((m.tau, m.accepted), (0.25, 8))


# --- C4 bootstrap -------------------------------------------------------------------------------------------------
class BootstrapTest(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(5)
        self.items = np.repeat([f"C-K-ITEM-{i:02d}" for i in range(30)], 2)
        self.wrong = rng.random(60) < 0.25
        self.scores = {"lr-scores-features-v1": np.where(self.wrong, 0.3, 0.7) + rng.normal(0, 0.2, 60),
                       "mlp-scores-features-v1": np.where(self.wrong, 0.35, 0.65) + rng.normal(0, 0.2, 60),
                       "lr-scores-only-v1": rng.random(60),
                       "baseline-top1-v1": np.round(rng.random(60), 1)}                    # ties

    def test_bootstrap_keeps_items_together_and_is_reproducible(self):
        """A reference bootstrap that rebuilds every resample photo by photo (all photos of each drawn item,
        both AURCs recomputed from scratch, one resample shared by all configurations) gives the same intervals;
        a fixed seed reproduces them."""
        n_res, seed = 300, 11
        got = comparisons.paired_item_bootstrap(self.scores, self.wrong, self.items, n_res, seed)
        item_ids, of_photo = np.unique(self.items, return_inverse=True)
        counts = comparisons.item_resample_counts(len(item_ids), n_res, seed)
        for c in got:
            deltas = []
            for row in counts:
                idx = np.repeat(np.arange(len(self.items)), row[of_photo])     # every photo of every drawn item
                self.assertTrue(all((self.items[idx] == it).sum() % 2 == 0 for it in set(self.items[idx])))
                deltas.append(metrics.aurc(self.scores[c.first][idx], self.wrong[idx])
                              - metrics.aurc(self.scores[c.second][idx], self.wrong[idx]))
            low, high = np.percentile(deltas, [2.5, 97.5])
            self.assertAlmostEqual(c.low, low, places=12)
            self.assertAlmostEqual(c.high, high, places=12)
            self.assertAlmostEqual(c.delta, metrics.aurc(self.scores[c.first], self.wrong)
                                   - metrics.aurc(self.scores[c.second], self.wrong), places=15)
        self.assertEqual(got, comparisons.paired_item_bootstrap(self.scores, self.wrong, self.items, n_res, seed))
        self.assertNotEqual(got, comparisons.paired_item_bootstrap(self.scores, self.wrong, self.items, n_res, seed + 1))
        self.assertEqual([(c.first, c.second) for c in got], list(comparisons.PRIMARY_COMPARISONS))
        self.assertEqual((got[0].photos, got[0].items, got[0].known_final_errors),
                         (60, 30, int(self.wrong.sum())))

    def test_every_configuration_is_evaluated_on_the_same_resample(self):
        same = {"a": self.scores["lr-scores-only-v1"], "b": self.scores["lr-scores-only-v1"].copy()}
        (c,) = comparisons.paired_item_bootstrap(same, self.wrong, self.items, 500, 1, pairs=(("a", "b"),))
        self.assertEqual((c.delta, c.low, c.high), (0.0, 0.0, 0.0))

    def test_resamples_with_no_errors_are_kept_and_counted(self):
        wrong = np.zeros(60, dtype=bool)
        wrong[[0, 1]] = True                                   # one item (both photos) holds every error
        n_res, seed = 2000, 2
        (c,) = comparisons.paired_item_bootstrap(self.scores, wrong, self.items, n_res, seed,
                                                 pairs=(comparisons.PRIMARY_COMPARISONS[0],))
        counts = comparisons.item_resample_counts(30, n_res, seed)
        no_error = int((counts[:, 0] == 0).sum())             # item 0 sorts first: C-K-ITEM-00
        self.assertGreater(no_error, 0)
        self.assertEqual((c.n_resamples, c.zero_error_resamples, c.undefined_auroc_resamples),
                         (n_res, no_error, no_error))
        self.assertEqual((c.known_final_errors, c.items_with_errors), (2, 1))

        all_correct = np.zeros(60, dtype=bool)
        (c,) = comparisons.paired_item_bootstrap(self.scores, all_correct, self.items, 400, 3,
                                                 pairs=(comparisons.PRIMARY_COMPARISONS[0],))
        self.assertEqual((c.delta, c.low, c.high, c.zero_error_resamples, c.undefined_auroc_resamples),
                         (0.0, 0.0, 0.0, 400, 400))
        self.assertTrue(c.includes_zero)


# --- C5 prevalence curve ------------------------------------------------------------------------------------------
class PrevalenceTest(unittest.TestCase):

    def test_prevalence_curve_equals_the_pooled_values_at_the_actual_composition(self):
        """Known 200 photos (150 accepted, 140 of them correct), grocery-unfamiliar 30 (6 accepted), out-of-domain
        10 (1 accepted). At pi_hat = 40/240 the curve is the pooled coverage 157/240 and selective accuracy
        140/157: exactly with fractions, and to rounding with floats."""
        g = prevalence.GroupCounts(known=200, known_accepted=150, known_accepted_correct=140, grocery=30,
                                   grocery_accepted=6, out_of_domain=10, out_of_domain_accepted=1)
        exact = prevalence.prevalence_point(Fraction(150, 200), Fraction(140, 200),
                                            prevalence.unfamiliar_acceptance(Fraction(6), 30, 1, 10),
                                            Fraction(40, 240))
        self.assertEqual(exact, (Fraction(157, 240), Fraction(140, 157)))
        cov, acc = prevalence.prevalence_point(g.c_k, g.a_k, g.a_u, g.pi_hat)
        self.assertAlmostEqual(cov, 157 / 240, places=14)
        self.assertAlmostEqual(acc, 140 / 157, places=14)
        self.assertEqual(g.q_hat, 0.75)
        q = g.q_hat                                             # A_U = q A_G + (1 - q) A_O when both groups exist
        self.assertAlmostEqual(g.a_u, q * 6 / 30 + (1 - q) * 1 / 10, places=15)
        self.assertIn(g.pi_hat, prevalence.pi_grid(g.pi_hat))
        self.assertEqual(len(prevalence.pi_grid()), 51)

    def test_prevalence_curve_handles_empty_unfamiliar_groups(self):
        """With one unfamiliar group empty, A_U is the other group's rate; with none, the curve stops at pi = 0."""
        self.assertEqual(prevalence.unfamiliar_acceptance(3, 12, 0, 0), 0.25)
        self.assertEqual(prevalence.unfamiliar_acceptance(0, 0, 1, 4), 0.25)
        self.assertTrue(math.isnan(prevalence.unfamiliar_acceptance(0, 0, 0, 0)))
        curve = prevalence.prevalence_curve(0.7, 0.65, math.nan, prevalence.pi_grid())
        self.assertEqual(len(curve), 1)
        self.assertEqual(curve[0][:2], (0.0, 0.7))
        self.assertAlmostEqual(curve[0][2], 0.65 / 0.7, places=15)

    def test_selective_accuracy_is_undefined_when_coverage_is_0(self):
        cov, acc = prevalence.prevalence_point(0.0, 0.0, 0.0, 0.3)
        self.assertEqual(cov, 0.0)
        self.assertTrue(math.isnan(acc))


# --- loading and joining -------------------------------------------------------------------------------------------
class DataTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_scores_are_joined_by_image_id_not_by_row_order(self):
        a = EvaluationWorkspace(Path(self.tmp.name) / "a")
        b = EvaluationWorkspace(Path(self.tmp.name) / "b",
                                rel_kw={"mutate": lambda rows: np.random.default_rng(9).shuffle(rows)})
        da, db = a.load(), b.load()
        self.assertEqual([p.image_id for p in da.final.photos], [p.image_id for p in db.final.photos])
        for cid in da.configs:
            np.testing.assert_array_equal(da.final.scores[cid], db.final.scores[cid])
            np.testing.assert_array_equal(da.dev.scores[cid], db.dev.scores[cid])

    def test_photos_get_their_group_and_diagnostic_rows_are_dropped(self):
        def add_diagnostic(rows):
            c1 = [r for _, r in cm.read_csv(ews.ws.run_dir("inference", ews.scored) / "predictions.csv",
                                            syn.C1_COLS, cm.Report(), "C1")]
            gsd = [r for r in c1 if r["split"] == "gsd_test"][:5]
            template = rows[0]
            for cid, method in syn.CONFIG_IDS.items():
                for r in gsd:
                    rows.append(dict(template, image_id=r["image_id"], split="gsd_test", method=method,
                                     method_config_id=cid, diagnostic="true",
                                     reliability_train_source="none" if method == "baseline" else "gsd_test",
                                     score=r["top1_prob"] if method == "baseline" else "0.5"))
        ews = EvaluationWorkspace.__new__(EvaluationWorkspace)
        ews.ws = syn.Workspace(Path(self.tmp.name))
        ews.train, ews.scored = syn.write_standard_runs(ews.ws, gsd_test=30)
        ews.rel = syn.write_reliability_run(ews.ws, ews.scored, ews.train, mutate=add_diagnostic)
        ev = ews.load()
        self.assertEqual({p.split for p in ev.final.photos} | {p.split for p in ev.dev.photos},
                         {"team_dev", "team_final"})
        self.assertEqual((len(ev.dev), len(ev.final)), (80, 172))
        counts = {g: len(ev.final.only(g)) for g in data.STRATA}
        self.assertEqual(counts, {"known": 160, "grocery_unfamiliar": 6, "out_of_domain": 6})
        self.assertTrue(all(p.wrong for p in ev.final.photos if p.stratum != "known"))
        self.assertEqual(list(ev.configs), list(syn.CONFIG_IDS))

    def test_a_final_photo_without_exactly_one_group_stops_the_run(self):
        ews = EvaluationWorkspace(Path(self.tmp.name))
        with self.assertRaisesRegex(data.InputError, "ZZAB"):
            ews.load({"grocery_unfamiliar": ["ZZAA"], "out_of_domain": []})
        with self.assertRaisesRegex(data.InputError, "ZZAA"):
            ews.load({"grocery_unfamiliar": ["ZZAA"], "out_of_domain": ["ZZAA", "ZZAB"]})

    def test_an_unfamiliar_final_photo_named_by_a_dropped_category_stops_the_run(self):
        ws = syn.Workspace(Path(self.tmp.name))
        inf = syn.write_gate_case(ws, "C1-APPROVAL-2")       # C-K-BANA-02 (final): Banana dropped from the list
        rel = syn.write_reliability_run(ws, inf, inf)
        with self.assertRaisesRegex(data.InputError, "C-K-BANA-02.*not an UNF:<code> label"):
            data.load_evaluation_data(ws.data_root, rel, {"grocery_unfamiliar": ["ZZAA"], "out_of_domain": []},
                                      ws.config_root)

    def test_photos_whose_label_kind_changed_are_listed(self):
        ws = syn.Workspace(Path(self.tmp.name))
        inf = syn.write_gate_case(ws, "C1-APPROVAL-1")       # C-K-BANA-01 (development): known -> unfamiliar
        rel = syn.write_reliability_run(ws, inf, inf)
        ev = data.load_evaluation_data(ws.data_root, rel, {"grocery_unfamiliar": ["ZZAA"], "out_of_domain": []},
                                       ws.config_root)
        self.assertEqual(sorted(p.image_id for p in ev.label_kind_changes),
                         ["C-K-BANA-01_CLT_1", "C-K-BANA-01_PLN_1"])
        cols, rows = reporting.label_kind_changes_table(ev.label_kind_changes)
        self.assertEqual([(r["label_kind_at_collection"], r["label_kind"]) for r in rows], [("known", "unfamiliar")] * 2)
        _, none = reporting.label_kind_changes_table(())
        self.assertEqual(none, [{"note": reporting.NO_CHANGES_NOTE}])

    def test_a_reliability_run_that_fails_its_checks_or_is_marked_failed_is_refused(self):
        ews = EvaluationWorkspace(Path(self.tmp.name))
        manifest = ews.ws.run_dir("reliability", ews.rel) / "run_manifest.json"
        m = json.loads(manifest.read_text(encoding="utf-8"))
        cm.write_json(manifest, dict(m, status="failed"))
        with self.assertRaisesRegex(data.InputError, "marked 'failed'"):
            ews.load()
        bad = syn.write_reliability_run(ews.ws, ews.scored, ews.train, mutate=lambda rows: rows.pop())
        with self.assertRaisesRegex(data.InputError, "fails its contract check"):
            data.load_evaluation_data(ews.ws.data_root, bad, syn.evaluation_config()["unfamiliar_strata"],
                                      ews.ws.config_root)


# --- no peeking --------------------------------------------------------------------------------------------------
class _FinalPhotosPoison:
    """Stands in for the final photos: any use fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"final photos were read during threshold selection ({name})")

    def __len__(self):
        raise AssertionError("final photos were read during threshold selection (len)")

    def __iter__(self):
        raise AssertionError("final photos were read during threshold selection (iter)")


class NoPeekingTest(unittest.TestCase):

    def test_team_final_rows_are_never_read_during_threshold_selection(self):
        """Threshold selection runs with the final photos replaced by an object that fails on any use, and a
        reliability run whose final scores are scrambled gives identical thresholds."""
        with tempfile.TemporaryDirectory() as tmp:
            ews = EvaluationWorkspace(Path(tmp))
            ev = ews.load()
            records = thresholds.choose_thresholds(ev)
            self.assertEqual(thresholds.choose_thresholds(dataclasses.replace(ev, final=_FinalPhotosPoison())),
                             records)

            def scramble_final(rows):
                rng = np.random.default_rng(1)
                for r in rows:
                    if r["split"] == "team_final" and r["method"] != "baseline":
                        r["score"] = repr(float(rng.random()))
            other = syn.write_reliability_run(ews.ws, ews.scored, ews.train, mutate=scramble_final)
            run_a, run_b = ews.run(make_figures=False), ews.run(other, make_figures=False)
            strip = lambda rows: [{k: v for k, v in r.items() if k not in reporting.PROVENANCE} for r in rows]
            self.assertEqual(strip(read_table(run_a / reporting.THRESHOLD_RECORDS)),
                             strip(read_table(run_b / reporting.THRESHOLD_RECORDS)))
            self.assertNotEqual(strip(read_table(run_a / "table_aurc.csv")), strip(read_table(run_b / "table_aurc.csv")))


# --- complete runs -----------------------------------------------------------------------------------------------
class RunTest(unittest.TestCase):
    """One synthetic evaluation run, checked file by file."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ews = EvaluationWorkspace(Path(cls.tmp.name))
        cls.run_dir = cls.ews.run()
        cls.manifest = json.loads((cls.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        cls.tables = {n: read_table(cls.run_dir / n) for names in reporting.RESULT_FILES.values() for n in names
                      if n.endswith(".csv")}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_groups_and_label_kind_changes_are_reported_separately(self):
        """Known, grocery-unfamiliar and out-of-domain results are separate, each with its counts, all-photo rows
        appear only alongside them, and every photo whose label_kind differs from label_kind_at_collection is
        listed (here none, stated in a note row)."""
        rows = self.tables["table_thresholds.csv"]
        for cid in syn.CONFIG_IDS:
            mine = [r for r in rows if r["method_config_id"] == cid]
            self.assertEqual([r["group"] for r in mine], list(reporting.GROUP_ORDER))
            by = {r["group"]: r for r in mine}
            for field in ("final_photos", "final_accepted", "final_accepted_errors", "final_wrong_predictions"):
                self.assertEqual(sum(int(by[g][field]) for g in data.STRATA), int(by["all"][field]))
            self.assertEqual([by[g]["final_photos"] for g in data.STRATA], ["160", "6", "6"])
            for r in mine:
                self.assertEqual(r["coverage_count"], f"{r['final_accepted']}/{r['final_photos']}")
                self.assertEqual(r["selective_risk_count"], f"{r['final_accepted_errors']}/{r['final_accepted']}")
            self.assertEqual(by["known"]["note"], reporting.KNOWN_COVERAGE_CAVEAT)
            self.assertIn("known 160/172, grocery-unfamiliar 6/172, out-of-domain 6/172", by["all"]["note"])
        self.assertEqual(self.tables["table_label_kind_changes.csv"][0]["note"], reporting.NO_CHANGES_NOTE)

    def test_results_package_has_the_requested_files_and_a_valid_manifest(self):
        """Every file in RESULT_FILES is written and records the run IDs; the manifest passes validate_c4."""
        upstream = f"{self.ews.rel};{self.ews.scored}"
        for name, rows in self.tables.items():
            with self.subTest(name):
                self.assertTrue(rows)
                self.assertEqual({(r["eval_run_id"], r["upstream_run_ids"]) for r in rows},
                                 {(self.manifest["run_id"], upstream)})
        self.assertEqual((self.manifest["stage"], self.manifest["status"]), ("evaluation", "ok"))
        self.assertEqual(self.manifest["upstream_run_ids"], [self.ews.rel, self.ews.scored])
        recorded = {Path(o["path"]).name for o in self.manifest["outputs"]}
        expected = {n for names in reporting.RESULT_FILES.values() for n in names}
        if not HAS_MATPLOTLIB:
            expected = {n for n in expected if n.endswith(".csv")}
        self.assertLessEqual(expected | {reporting.THRESHOLD_RECORDS, rev.SUMMARY}, recorded)
        p = subprocess.run([sys.executable, str(REPO / "validators" / "validate_c4.py"),
                            str(self.run_dir / "run_manifest.json"), "--data-root", str(self.ews.ws.data_root)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("RESULT: PASS", p.stdout)

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_figures_carry_the_run_ids(self):
        from PIL import Image
        for name in ("fig_risk_coverage_known.png", "fig_prevalence_sensitivity.png"):
            with self.subTest(name), Image.open(self.run_dir / name) as im:
                self.assertIn(self.manifest["run_id"], im.info["Description"])
                self.assertIn(self.ews.rel, im.info["Description"])

    def test_wording_rules_hold_in_every_table(self):
        for name in list(self.tables) + [reporting.THRESHOLD_RECORDS]:
            text = (self.run_dir / name).read_text(encoding="utf-8").lower()
            for word in reporting.FORBIDDEN_WORDS:
                self.assertNotIn(word, text, name)
        for r in self.tables["table_aurc.csv"]:
            if r["row"] == "delta_aurc":
                includes = float(r["ci_low"]) <= 0 <= float(r["ci_high"])
                self.assertEqual(comparisons.INTERVAL_INCLUDES_ZERO in r["note"], includes)
                self.assertIn(comparisons.INTERVAL_CAVEAT, r["note"])
                self.assertEqual(r["n_resamples"], str(comparisons.N_BOOTSTRAP))
                self.assertRegex(r["zero_error_resamples_count"], r"^\d+/10000$")
        for r in self.tables["table_matched_coverage.csv"]:
            self.assertEqual(r["label"], reporting.MATCHED_COVERAGE_LABEL)

    def test_literal_target_and_prevalence_curve_agree_with_the_pooled_counts(self):
        r5 = {r["method_config_id"]: r for r in self.tables["table_literal_target.csv"]}
        r6 = [r for r in self.tables["table_prevalence_sensitivity.csv"] if r["actual_share"] == "yes"]
        self.assertEqual(sorted(r["method_config_id"] for r in r6), sorted(syn.CONFIG_IDS))
        for r in r6:
            pooled = r5[r["method_config_id"]]
            self.assertEqual((r["coverage"], r["selective_accuracy"]), (pooled["coverage"], pooled["selective_accuracy"]))
        for r in r5.values():
            n, a, e = int(r["final_photos"]), int(r["final_accepted"]), int(r["final_accepted_errors"])
            self.assertEqual(r["coverage_at_least_80"], "yes" if 5 * a >= 4 * n else "no")
            self.assertEqual(r["accuracy_at_least_95"], "yes" if a > 0 and 20 * e <= a else "no")

    def test_thresholds_are_recorded_and_applied_unchanged(self):
        records = {r["method_config_id"]: r for r in read_table(self.run_dir / reporting.THRESHOLD_RECORDS)}
        for r in self.tables["table_thresholds.csv"] + self.tables["table_literal_target.csv"]:
            self.assertEqual(r["tau"], records[r["method_config_id"]]["tau"])
        ev = self.ews.load()
        for cid, rec in thresholds.choose_thresholds(ev).items():
            self.assertEqual(records[cid]["tau"], reporting.tau_text(rec.tau))
            self.assertEqual(records[cid]["branch"], rec.branch)

    def test_a_rerun_gives_identical_results_in_a_new_folder(self):
        again = self.ews.run()
        self.assertNotEqual(again, self.run_dir)
        strip = lambda rows: [{k: v for k, v in r.items() if k != "eval_run_id"} for r in rows]
        for name in self.tables:
            self.assertEqual(strip(read_table(again / name)), strip(self.tables[name]), name)


class RunRefusalTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_runs_without_unfamiliar_photos_stop_the_curve_at_pi_0(self):
        ews = EvaluationWorkspace(Path(self.tmp.name), unfamiliar_items=0)
        run_dir = ews.run()
        rows = read_table(run_dir / "table_prevalence_sensitivity.csv")
        self.assertEqual({r["pi"] for r in rows}, {"0.000000"})
        self.assertTrue(all(reporting.NO_UNFAMILIAR_NOTE in r["note"] for r in rows))

    def test_a_run_missing_a_primary_configuration_is_refused_before_any_folder_exists(self):
        ews = EvaluationWorkspace(Path(self.tmp.name))
        only = syn.write_reliability_run(ews.ws, ews.scored, ews.train,
                                         configs={"baseline-top1-v1": "baseline", "lr-scores-features-v1": "lr"})
        with self.assertRaisesRegex(rev.RunRefused, "mlp-scores-features-v1"):
            ews.run(only)
        self.assertFalse((ews.ws.data_root / "outputs" / "evaluation").exists())

    def test_a_results_package_that_fails_its_checks_is_kept_and_marked_failed(self):
        ews = EvaluationWorkspace(Path(self.tmp.name))
        with mock.patch.object(reporting, "FORBIDDEN_WORDS", ("known",)), \
                self.assertRaisesRegex(rev.RunFailed, "run marked failed"):
            ews.run(make_figures=False)
        (run_dir,) = (ews.ws.data_root / "outputs" / "evaluation").iterdir()
        self.assertEqual(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["status"], "failed")

    def test_command_line_refuses_the_unset_repository_config_and_runs_a_valid_one(self):
        ews = EvaluationWorkspace(Path(self.tmp.name))
        base = [sys.executable, str(REPO / "src" / "evaluation" / "run_evaluation.py"), "--reliability-run", ews.rel,
                "--data-root", str(ews.ws.data_root)]
        p = subprocess.run(base, capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("is null (not chosen yet)", p.stdout)
        self.assertIn("RESULT: REFUSED", p.stdout)
        p = subprocess.run(base + ["--config", ews.config, "--config-root", str(ews.ws.config_root), "--no-figures"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("RESULT: OK outputs/evaluation/eval-", p.stdout)

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn is not installed")
    def test_a_reliability_run_from_the_reliability_stage_evaluates_end_to_end(self):
        from reliability import run_reliability
        ws = syn.Workspace(Path(self.tmp.name))
        train, scored = syn.write_standard_runs(ws)
        rel_dir = run_reliability.reliability_run(scored, [train], ws.data_root, ws.write_config(syn.reliability_config()),
                                                  ws.config_root, out=quiet(), **syn.RUN_KW)
        cfg = ws.write_config(syn.evaluation_config(), "synthetic-eval.json", stage="evaluation")
        run_dir = rev.evaluation_run(rel_dir.name, ws.data_root, cfg, ws.config_root, out=quiet(),
                                     make_figures=False, **syn.RUN_KW)
        aurc = {r["method_config_id"]: float(r["value"]) for r in read_table(run_dir / "table_aurc.csv")
                if r["row"] == "aurc"}
        self.assertEqual(set(aurc), set(syn.CONFIG_IDS))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in aurc.values()))


if __name__ == "__main__":
    unittest.main()
