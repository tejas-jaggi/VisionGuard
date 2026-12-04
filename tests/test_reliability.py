"""Tests for the reliability stage (src/reliability/). Synthetic data only, in temporary folders.

ConfigTest checks the run config and the command-line entry point; InputTest, TrainingRowsTest and
TrainedRunTest check the stage's parts; AcceptanceTest holds one test per acceptance criterion of the stage.
Tests that fit logistic regression or the MLP need scikit-learn and are skipped without it."""
import contextlib
import csv
import dataclasses
import importlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "validators", REPO / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import validate_c2                                        # noqa: E402  (contract-2 method_config_id pattern)
import synthetic_runs as syn                              # noqa: E402
from reliability import data, methods                     # noqa: E402
from reliability import run_reliability as rr             # noqa: E402
from reliability import training_table as tt             # noqa: E402

CONFIG = REPO / "configs" / "reliability" / "reliability-v1.json"
ALLOWED = REPO / "configs" / "reliability" / "allowed_values.json"
SCRIPT = REPO / "src" / "reliability" / "run_reliability.py"
SOURCES = {"none", "gsd_test", "crossfit_gsd_train"}
BASELINE_ONLY = {"description": "baseline only", "methods": [{"method_config_id": "baseline-top1-v1", "method": "baseline"}]}
TRAINED_IDS = ("lr-scores-features-v1", "mlp-scores-features-v1", "lr-scores-only-v1")
needs_sklearn = unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")


def read_scores(run_dir):
    with open(Path(run_dir) / "reliability_scores.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def scores_by_key(run_dir):
    return {(r["image_id"], r["method_config_id"]): r["score"] for r in read_scores(run_dir)}


def auroc(scores, positive):
    """Probability that a random correct prediction scores above a random wrong one (ties count 1/2)."""
    s, pos = np.asarray(scores, dtype=float), np.asarray(positive, dtype=bool)
    p, n = s[pos], s[~pos]
    return ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))


def run_quietly(ws, scored, training, config_path):
    return rr.reliability_run(scored, training, ws.data_root, config_path, ws.config_root, out=io.StringIO(),
                              **syn.RUN_KW)


def main_quietly(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        status = rr.main(argv)
    return status, buf.getvalue()


def cli(*args):
    return subprocess.run([sys.executable, "-I", "-B", *map(str, args)], capture_output=True, text=True)


def reliability_runs(ws):
    d = ws.data_root / "outputs" / "reliability"
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


class WorkspaceTest(unittest.TestCase):
    """A fresh synthetic workspace per test."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ws = syn.Workspace(tmp.name)

    def argv(self, scored, training=(), config="configs/reliability/synthetic-v1.json"):
        return (["--scored-inference-run", scored, "--config", config, "--data-root", str(self.ws.data_root),
                 "--config-root", str(self.ws.config_root)] + [a for t in training for a in ("--training-inference-run", t)])


class ConfigTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(CONFIG.read_text(encoding="utf-8"))

    def test_every_module_imports_without_optional_dependencies(self):
        for name in ("data", "training_table", "methods", "run_reliability"):
            with self.subTest(module=name):
                p = cli("-c", f"import sys; sys.modules['sklearn'] = None; sys.path.insert(0, {str(REPO / 'src')!r}); "
                              f"import reliability.{name}")
                self.assertEqual(p.returncode, 0, p.stderr)

    def test_method_config_ids_are_unique_and_match_the_contract_pattern(self):
        ids = [m["method_config_id"] for m in self.cfg["methods"]]
        self.assertEqual(len(ids), len(set(ids)))
        for m in self.cfg["methods"]:
            self.assertIn(m["method"], methods.METHODS)
            self.assertRegex(m["method_config_id"], validate_c2.CONFIG_ID_RE)
            self.assertTrue(m["method_config_id"].startswith(m["method"] + "-"), m["method_config_id"])

    def test_trained_configurations_name_an_input_set_and_the_baseline_none(self):
        for m in self.cfg["methods"]:
            if m["method"] == "baseline":
                self.assertNotIn("inputs", m)
            else:
                self.assertIn(m.get("inputs"), data.INPUT_SETS, m["method_config_id"])

    def test_training_source_is_an_allowed_trained_source(self):
        allowed = json.loads(ALLOWED.read_text(encoding="utf-8"))["reliability_train_sources"]
        self.assertIn(self.cfg["reliability_train_source"], allowed)
        self.assertNotEqual(self.cfg["reliability_train_source"], "none")

    def test_repository_config_refuses_to_run_until_its_values_are_chosen(self):
        problems = rr.config_problems(self.cfg, SOURCES)
        self.assertIn("config.cross_validation.n_folds is null (not chosen yet)", problems)
        self.assertIn("config.mlp.search_grid is null (not chosen yet)", problems)
        self.assertTrue(all("is null" in p for p in problems), problems)

    def test_synthetic_test_settings_fill_every_unset_value(self):
        self.assertEqual(rr.config_problems(syn.reliability_config(), SOURCES), [])

    def test_invalid_configurations_are_refused(self):
        base = syn.reliability_config()
        lr = {"method_config_id": "lr-x-v1", "method": "lr", "inputs": "scores"}
        cases = {
            "duplicate id": dict(methods=base["methods"] + [base["methods"][0]]),
            "id pattern": dict(methods=[dict(lr, method_config_id="LR-x-1")]),
            "id prefix": dict(methods=[dict(lr, method_config_id="mlp-x-v1")]),
            "baseline inputs": dict(methods=[{"method_config_id": "baseline-x-v1", "method": "baseline", "inputs": "scores"}]),
            "derived inputs": dict(methods=[dict(lr, inputs="top1+margin")]),
            "unknown method": dict(methods=[{"method_config_id": "svm-x-v1", "method": "svm", "inputs": "scores"}]),
            "source none": dict(reliability_train_source="none"),
            "cross-fitting": dict(reliability_train_source="crossfit_gsd_train"),
            "one fold": dict(cross_validation={"n_folds": 1, "selection_metric": "roc_auc"}),
            "empty grid": dict(lr={"estimator": {}, "search_grid": {"C": []}}),
            "missing seed": dict(seeds={"folds": 0, "lr": 0}),
        }
        for what, change in cases.items():
            with self.subTest(case=what):
                self.assertNotEqual(rr.config_problems(dict(base, **change), SOURCES), [])

    def test_entry_point_shows_its_usage(self):
        p = cli(SCRIPT, "--help")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--scored-inference-run", p.stdout)


class InputTest(WorkspaceTest):

    def test_arrays_are_joined_by_image_id_not_by_row_order(self):
        def shuffle(st):
            order = np.random.default_rng(1).permutation(len(st["ids"]))
            st["ids"] = [st["ids"][i] for i in order]
            st["logits"], st["features"] = st["logits"][order], st["features"][order]
        kw = dict(gsd_test=30, dev_items=3, final_items=3, seed=5)
        a = syn.write_inference_run(self.ws, "inf-20261202-100000-0001", **kw)
        b = syn.write_inference_run(self.ws, "inf-20261202-100000-0002", mutate=shuffle, **kw)
        ra, rb = (data.load_inference_run(self.ws.data_root, r, self.ws.config_root) for r in (a, b))
        npz_b = np.load(self.ws.run_dir("inference", b) / "arrays.npz")
        self.assertNotEqual(npz_b["image_id"].tolist(), [r["image_id"] for r in rb.rows])     # really shuffled
        rows = range(len(ra.rows))
        for input_set in data.INPUT_SETS:
            np.testing.assert_array_equal(data.model_inputs(ra, rows, input_set), data.model_inputs(rb, rows, input_set))

    def test_model_inputs_are_the_softmax_vector_then_the_features_and_nothing_else(self):
        inf = syn.write_inference_run(self.ws, syn.SCORED_INF, gsd_test=20, dev_items=2, final_items=2, n_features=16)
        run = data.load_inference_run(self.ws.data_root, inf, self.ws.config_root)
        rows = list(range(len(run.rows)))
        scores = data.model_inputs(run, rows, "scores")
        both = data.model_inputs(run, rows, "scores+features")
        self.assertEqual(scores.shape, (len(rows), len(syn.NAMES)))
        self.assertEqual(both.shape, (len(rows), len(syn.NAMES) + 16))
        np.testing.assert_allclose(scores.sum(axis=1), 1.0, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(both[:, :len(syn.NAMES)], scores)
        np.testing.assert_array_equal(both[:, len(syn.NAMES):], run.features.astype(np.float64))
        for i, r in enumerate(run.rows):
            self.assertEqual(syn.NAMES[int(np.argmax(scores[i]))], r["pred_label"])
            self.assertAlmostEqual(float(scores[i].max()), float(r["top1_prob"]), delta=1e-6)

    def test_a_run_failing_the_contract_1_check_is_refused(self):
        inf = syn.write_gate_case(self.ws, "G1-7")                     # top1_prob does not match the logits
        with self.assertRaisesRegex(data.InputError, r"C1\.top1_softmax"):
            data.load_inference_run(self.ws.data_root, inf, self.ws.config_root)
        self.ws.write_config(BASELINE_ONLY)
        status, out = main_quietly(self.argv(inf))
        self.assertEqual(status, 1)
        self.assertIn("RESULT: REFUSED", out)
        self.assertEqual(reliability_runs(self.ws), [])

    def test_a_missing_or_malformed_run_id_is_refused(self):
        for bad in ("inf-20261202-120000-ffff", "rel-20261202-120000-ffff", "../inference"):
            with self.subTest(run_id=bad), self.assertRaises(data.InputError):
                data.load_inference_run(self.ws.data_root, bad, self.ws.config_root)


class TrainingRowsTest(WorkspaceTest):

    def test_target_is_1_exactly_when_the_prediction_is_correct(self):
        inf = syn.write_inference_run(self.ws, syn.TRAIN_INF, gsd_test=300)
        run = data.load_inference_run(self.ws.data_root, inf, self.ws.config_root)
        idx, y = tt.build_training_table(run)
        self.assertEqual(set(y.tolist()), {0, 1})
        for i, target in zip(idx, y):
            self.assertEqual(target, int(run.rows[i]["pred_label"] == run.rows[i]["true_label"]))

    def test_a_missing_classifier_record_refuses_rather_than_trusting_the_rows(self):
        inf = syn.write_inference_run(self.ws, syn.TRAIN_INF, gsd_test=50)
        with self.assertRaisesRegex(tt.LeakageError, "cannot be confirmed"):
            tt.load_classifier_manifest(self.ws.data_root, syn.CLF)
        self.ws.write_config(syn.reliability_config())
        syn.write_inference_run(self.ws, syn.SCORED_INF, dev_items=2, final_items=2)
        status, out = main_quietly(self.argv(syn.SCORED_INF, [inf]))
        self.assertEqual(status, 1)
        self.assertIn("cannot be confirmed", out)
        self.assertEqual(reliability_runs(self.ws), [])

    def test_training_and_scored_runs_must_come_from_the_same_classifier(self):
        other = "clf-20261202-081500-5c02"
        syn.write_classifier_run(self.ws)
        syn.write_classifier_run(self.ws, run_id=other)
        syn.write_inference_run(self.ws, syn.TRAIN_INF, gsd_test=100)
        syn.write_inference_run(self.ws, syn.SCORED_INF, dev_items=2, final_items=2, classifier_run_id=other)
        cfg = self.ws.write_config(syn.reliability_config())
        with self.assertRaisesRegex(rr.RunRefused, "same classifier run"):
            run_quietly(self.ws, syn.SCORED_INF, [syn.TRAIN_INF], cfg)
        self.assertEqual(reliability_runs(self.ws), [])

    def test_trained_configurations_need_exactly_one_training_run(self):
        syn.write_standard_runs(self.ws)
        cfg = self.ws.write_config(syn.reliability_config())
        for training in ([], [syn.TRAIN_INF, syn.TRAIN_INF]):
            with self.subTest(training=training), self.assertRaisesRegex(rr.RunRefused, "exactly one"):
                run_quietly(self.ws, syn.SCORED_INF, training, cfg)
        self.ws.write_config(BASELINE_ONLY, "baseline-v1.json")
        with self.assertRaisesRegex(rr.RunRefused, "no trained method"):
            run_quietly(self.ws, syn.SCORED_INF, [syn.TRAIN_INF], "configs/reliability/baseline-v1.json")


@needs_sklearn
class TrainedRunTest(unittest.TestCase):
    """One full four-configuration run on the standard synthetic runs, shared by these tests."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ws = syn.Workspace(cls.tmp.name)
        syn.write_standard_runs(cls.ws)
        cls.cfg = cls.ws.write_config(syn.reliability_config())
        cls.run_dir = run_quietly(cls.ws, syn.SCORED_INF, [syn.TRAIN_INF], cls.cfg)
        cls.summary = json.loads((cls.run_dir / "training_summary.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_both_input_sets_use_the_same_rows_folds_seed_and_search_grid(self):
        lr = {c["method_config_id"]: c for c in self.summary["configurations"] if c["method"] == "lr"}
        both, only = lr["lr-scores-features-v1"], lr["lr-scores-only-v1"]
        for key in ("seed", "estimator", "selection_metric"):
            self.assertEqual(both[key], only[key], key)
        self.assertEqual([c["params"] for c in both["candidates"]], [c["params"] for c in only["candidates"]])
        self.assertEqual((both["input_width"], only["input_width"]), (len(syn.NAMES) + 16, len(syn.NAMES)))
        folds = self.summary["folds"]                    # one fold assignment, recorded once, used by every config
        self.assertEqual((folds["n_folds"], folds["seed"]), (3, 0))
        rows = self.summary["training_rows"]
        self.assertEqual(rows["training_rows"], rows["correct_predictions"] + rows["wrong_predictions"])
        self.assertGreater(rows["gsd_test_out_of_list_rows_excluded"], 0)

    def test_selection_is_recorded_and_the_saved_models_reproduce_the_scores(self):
        import joblib
        scored = data.load_inference_run(self.ws.data_root, syn.SCORED_INF, self.ws.config_root)
        team = [i for i, r in enumerate(scored.rows) if r["split"] in ("team_dev", "team_final")]
        written = scores_by_key(self.run_dir)
        for c in self.summary["configurations"]:
            with self.subTest(config=c["method_config_id"]):
                self.assertIn(c["selected_params"], [k["params"] for k in c["candidates"]])
                model = joblib.load(self.run_dir / "models" / f"{c['method_config_id']}.joblib")
                again = methods.predict_scores(model, data.model_inputs(scored, team, c["inputs"]))
                self.assertEqual([repr(float(s)) for s in again],
                                 [written[(scored.rows[i]["image_id"], c["method_config_id"])] for i in team])

    def test_a_rerun_gets_a_new_folder_and_identical_scores(self):
        again = run_quietly(self.ws, syn.SCORED_INF, [syn.TRAIN_INF], self.cfg)
        self.assertNotEqual(again.name, self.run_dir.name)
        self.assertEqual(scores_by_key(again), scores_by_key(self.run_dir))

    def test_team_labels_never_change_a_score(self):
        def relabel(st):                                  # every known team photo gets another known label
            for r in st["rows"]:
                if r["source"] == "team" and r["label_kind"] == "known":
                    r["true_label"] = syn.NAMES[(syn.NAMES.index(r["true_label"]) + 1) % len(syn.NAMES)]
        other = "inf-20261202-093000-0b03"
        syn.write_inference_run(self.ws, other, dev_items=40, final_items=80, unfamiliar_items=6, seed=1, mutate=relabel)
        relabelled = run_quietly(self.ws, other, [syn.TRAIN_INF], self.cfg)
        self.assertEqual(scores_by_key(relabelled), scores_by_key(self.run_dir))


class AcceptanceTest(WorkspaceTest):
    """One test per acceptance criterion of the reliability stage."""

    def test_provenance_every_training_row_is_gsd_test_and_unseen_by_the_classifier(self):
        """Every training row is gsd_test with in_classifier_training=false and no gsd_test image is in the
        training set recorded by the classifier run; otherwise check_provenance raises LeakageError."""
        syn.write_classifier_run(self.ws)
        inf = syn.write_inference_run(self.ws, syn.TRAIN_INF, gsd_test=200, gsd_train=20, dev_items=2)
        run = data.load_inference_run(self.ws.data_root, inf, self.ws.config_root)
        tt.check_provenance(run, tt.load_classifier_manifest(self.ws.data_root, syn.CLF))
        idx, _ = tt.build_training_table(run)
        self.assertGreater(len(idx), 0)
        for i in idx:
            self.assertEqual((run.rows[i]["split"], run.rows[i]["in_classifier_training"]), ("gsd_test", "false"))

        bad_records = {"gsd_test in the training set": ("gsd_train", "gsd_test"), "no training splits": ()}
        for what, splits in bad_records.items():
            with self.subTest(record=what):
                syn.write_classifier_run(self.ws, training_splits=splits)
                with self.assertRaises(tt.LeakageError):
                    tt.check_provenance(run, tt.load_classifier_manifest(self.ws.data_root, syn.CLF))
        good = dict(tt.load_classifier_manifest(self.ws.data_root, syn.CLF), training_set={"splits": ["gsd_train"]})
        tt.check_provenance(run, good)
        for what, change in {"no training_set": {"training_set": None}, "failed run": {"status": "failed"},
                             "another run": {"run_id": "clf-20261202-081500-5c02"}}.items():
            with self.subTest(record=what), self.assertRaises(tt.LeakageError):
                tt.check_provenance(run, {**good, **change})

    def test_leakage_refusal_exits_1_rather_than_train_on_a_classifier_training_row(self):
        syn.write_classifier_run(self.ws)
        inf = syn.write_inference_run(self.ws, syn.TRAIN_INF, gsd_test=100)
        run = data.load_inference_run(self.ws.data_root, inf, self.ws.config_root)
        rows = [dict(r) for r in run.rows]                # in memory, past the contract-1 check
        next(r for r in rows if r["split"] == "gsd_test" and r["label_kind"] == "known")["in_classifier_training"] = "true"
        with self.assertRaisesRegex(tt.LeakageError, "refusing to train"):
            tt.build_training_table(dataclasses.replace(run, rows=rows))

        def leak(st):
            next(r for r in st["rows"] if r["split"] == "gsd_test")["in_classifier_training"] = "true"
        syn.write_inference_run(self.ws, "inf-20261202-090500-0a02", gsd_test=100, mutate=leak)
        syn.write_inference_run(self.ws, syn.SCORED_INF, dev_items=3, final_items=3)
        self.ws.write_config(syn.reliability_config())
        cases = {"row marked in_classifier_training=true": ("inf-20261202-090500-0a02", ("gsd_train",), "gsd_test_leakage"),
                 "gsd_test in the classifier's training set": (syn.TRAIN_INF, ("gsd_train", "gsd_test"), "lists gsd_test")}
        for what, (training_run, clf_splits, message) in cases.items():
            with self.subTest(case=what):
                syn.write_classifier_run(self.ws, training_splits=clf_splits)
                status, out = main_quietly(self.argv(syn.SCORED_INF, [training_run]))
                self.assertEqual(status, 1, out)
                self.assertIn(message, out)
                self.assertIn("RESULT: REFUSED", out)
                self.assertEqual(reliability_runs(self.ws), [])

    def test_primary_configurations_exclude_out_of_list_rows(self):
        """Primary training rows have label_kind=known; out-of-list rows appear only with include_out_of_list."""
        inf = syn.write_inference_run(self.ws, syn.TRAIN_INF, gsd_test=300, out_of_list_share=0.3)
        run = data.load_inference_run(self.ws.data_root, inf, self.ws.config_root)
        out_of_list = [i for i, r in enumerate(run.rows) if r["split"] == "gsd_test" and r["label_kind"] == "unfamiliar"]
        self.assertGreater(len(out_of_list), 0)
        idx, _ = tt.build_training_table(run)
        self.assertEqual({run.rows[i]["label_kind"] for i in idx}, {"known"})
        idx2, y2 = tt.build_training_table(run, include_out_of_list=True)
        self.assertEqual(sorted(idx2.tolist()), sorted(idx.tolist() + out_of_list))
        self.assertEqual({int(t) for i, t in zip(idx2, y2) if i in set(out_of_list)}, {0})

    def test_baseline_score_equals_top1_prob_exactly(self):
        """Every baseline score is the top1_prob text of its contract-1 row, unchanged."""
        inf = syn.write_gate_case(self.ws)
        run_dir = run_quietly(self.ws, inf, [], self.ws.write_config(BASELINE_ONLY))
        c1 = {r["image_id"]: r for r in data.load_inference_run(self.ws.data_root, inf, self.ws.config_root).rows}
        rows = read_scores(run_dir)
        self.assertEqual(len(rows), sum(r["split"] in ("team_dev", "team_final") for r in c1.values()))
        for r in rows:
            self.assertEqual((r["method"], r["reliability_train_source"]), ("baseline", "none"))
            self.assertEqual(r["score"], c1[r["image_id"]]["top1_prob"])

    @needs_sklearn
    def test_lr_and_mlp_rank_correct_above_wrong_better_than_chance_on_a_planted_signal(self):
        """On a synthetic run with a planted signal, each trained configuration's error-detection AUROC is
        clearly above 0.5; with no planted signal it is not. This tests the code, not the method."""
        results = {}
        for signal in (1.0, 0.0):
            ws = syn.Workspace(Path(self.ws.root) / f"signal-{signal}")
            syn.write_standard_runs(ws, signal=signal)
            run_dir = run_quietly(ws, syn.SCORED_INF, [syn.TRAIN_INF], ws.write_config(syn.reliability_config()))
            c1 = {r["image_id"]: r for r in data.load_inference_run(ws.data_root, syn.SCORED_INF, ws.config_root).rows}
            for cid in TRAINED_IDS:
                pairs = [(float(r["score"]), c1[r["image_id"]]["pred_label"] == c1[r["image_id"]]["true_label"])
                         for r in read_scores(run_dir)
                         if r["method_config_id"] == cid and c1[r["image_id"]]["label_kind"] == "known"]
                results[signal, cid] = auroc(*zip(*pairs))
        for cid in TRAINED_IDS:
            with self.subTest(config=cid):
                self.assertGreater(results[1.0, cid], 0.6, results)
                self.assertLess(results[0.0, cid], 0.65, results)

    @needs_sklearn
    def test_run_output_passes_the_contract_2_and_contract_4_validators(self):
        """A run writes one score per team_dev/team_final photo and method configuration, and validate_c2 and
        validate_c4 both exit 0."""
        syn.write_standard_runs(self.ws)
        run_dir = run_quietly(self.ws, syn.SCORED_INF, [syn.TRAIN_INF], self.ws.write_config(syn.reliability_config()))
        p2 = cli(REPO / "validators" / "validate_c2.py", run_dir, "--data-root", self.ws.data_root,
                 "--config-root", self.ws.config_root)
        p4 = cli(REPO / "validators" / "validate_c4.py", run_dir / "run_manifest.json", "--data-root", self.ws.data_root)
        self.assertEqual(p2.returncode, 0, p2.stdout)
        self.assertEqual(p4.returncode, 0, p4.stdout)
        team = [r["image_id"] for r in data.load_inference_run(self.ws.data_root, syn.SCORED_INF, self.ws.config_root).rows
                if r["split"] in ("team_dev", "team_final")]
        rows = read_scores(run_dir)
        configs = [m["method_config_id"] for m in syn.reliability_config()["methods"]]
        self.assertEqual(sorted((r["image_id"], r["method_config_id"]) for r in rows),
                         sorted((i, c) for i in team for c in configs))
        self.assertEqual({r["diagnostic"] for r in rows}, {"false"})
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["status"], m["scored_inference_run_id"], m["training_inference_run_ids"]),
                         ("ok", syn.SCORED_INF, [syn.TRAIN_INF]))
        self.assertEqual(m["upstream_run_ids"], [syn.SCORED_INF, syn.TRAIN_INF, syn.CLF])
        self.assertEqual(sorted(e["path"].rsplit("/", 1)[-1] for e in m["outputs"]),
                         sorted(["reliability_scores.csv", "training_summary.json"] + [f"{c}.joblib" for c in TRAINED_IDS]))

    def test_baseline_only_run_from_the_command_line_passes_both_validators(self):
        """The command-line entry point end to end, on the interface gate's C1-CLEAN case, without scikit-learn."""
        inf = syn.write_gate_case(self.ws)
        self.ws.write_config(BASELINE_ONLY)
        p = cli("-c", "import runpy, sys; sys.modules['sklearn'] = None; "
                      f"sys.argv = ['run_reliability.py'] + {self.argv(inf)!r}; "
                      f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("RESULT: OK", p.stdout)
        (run_id,) = reliability_runs(self.ws)
        run_dir = self.ws.run_dir("reliability", run_id)
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["status"], m["training_inference_run_ids"], m["upstream_run_ids"]), ("ok", [], [inf]))
        p2 = cli(REPO / "validators" / "validate_c2.py", run_dir, "--data-root", self.ws.data_root,
                 "--config-root", self.ws.config_root)
        p4 = cli(REPO / "validators" / "validate_c4.py", run_dir / "run_manifest.json", "--data-root", self.ws.data_root)
        self.assertEqual((p2.returncode, p4.returncode), (0, 0), p2.stdout + p4.stdout)

    def test_repository_config_is_refused_while_values_are_unset(self):
        inf = syn.write_gate_case(self.ws)
        shutil.copy(CONFIG, self.ws.config_root / "configs" / "reliability" / "reliability-v1.json")
        status, out = main_quietly(self.argv(inf, [inf], "configs/reliability/reliability-v1.json"))
        self.assertEqual(status, 1)
        self.assertIn("is null (not chosen yet)", out)
        self.assertEqual(reliability_runs(self.ws), [])


if __name__ == "__main__":
    unittest.main()
