"""Reliability run: one inference run's development and final-evaluation photos -> reliability_scores.csv
(contract 2) + run_manifest.json (contract 4).

Usage: python src/reliability/run_reliability.py --scored-inference-run INF_RUN_ID
                                                 [--training-inference-run INF_RUN_ID]
                                                 [--config configs/reliability/reliability-v1.json]
                                                 [--data-root DIR] [--config-root DIR]

Steps, in order. Steps 1-3 refuse the run (exit 1) before anything is written or any run folder exists.
  1. Read the run config; refuse to start while any value in it is null or invalid.
  2. Read the scored inference run and the training inference run, each only after it passes the contract-1
     validator (data.load_inference_run).
  3. Prove the training rows are free of leakage, then build them and their stratified folds
     (training_table, methods.make_folds). Training and scored runs must come from the same classifier run.
  4. In a new, write-once run folder VG_DATA_ROOT/outputs/reliability/<rel_run_id>/: fit each trained
     method configuration on the training rows and score every team_dev and team_final photo of the scored
     run with every configuration; write reliability_scores.csv, training_summary.json (how each
     configuration was selected) and the fitted models under models/. The scores file is checked with the
     contract-2 validator before the run is marked ok; a failed check marks the run failed.
  5. Check the finished folder with the contract-2 and contract-4 validators.
Exit 0 = run written and valid; 1 = refused, failed or invalid. A run made from uncommitted code records
git_dirty=true and is never used for final results."""
import argparse
import hashlib
import importlib.util
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # puts src/ on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validators"))
from foundation import common as cm                                   # noqa: E402
from foundation import run_manifest as rm                             # noqa: E402
from foundation.c4_checks import check_manifest                       # noqa: E402
from reliability import data, methods                                 # noqa: E402
from reliability import training_table as tt                          # noqa: E402
import validate_c2                                                    # noqa: E402  (contract-2 validator, self-check)

DEFAULT_CONFIG = "configs/reliability/reliability-v1.json"
C2_COLS = cm.contract_columns("c2_reliability_scores", "reliability_scores.csv")
IMPLEMENTED_SOURCES = (tt.TRAIN_SPLIT,)


class RunRefused(RuntimeError):
    """The run cannot start; nothing was written and no run folder was created."""


class RunFailed(RuntimeError):
    """The run started, but its output failed a check; the run folder is kept and marked failed."""


# --- step 1: config -------------------------------------------------------------------------------
def _nulls(node, path="config"):
    if node is None:
        yield path
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _nulls(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _nulls(v, f"{path}[{i}]")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def config_problems(cfg, allowed_sources):
    """Every reason the run config cannot be used, as messages; an empty list means it can run."""
    if not isinstance(cfg, dict):
        return ["the config must be a JSON object"]
    problems = [f"{p} is null (not chosen yet)" for p in _nulls(cfg)]
    if problems:
        return problems
    configs = cfg.get("methods")
    if not isinstance(configs, list) or not configs or not all(isinstance(m, dict) for m in configs):
        return ["methods must be a non-empty list of method configurations"]
    for m in configs:
        cid, method = m.get("method_config_id"), m.get("method")
        if method not in methods.METHODS:
            problems.append(f"{cid}: method {method!r} must be one of {methods.METHODS}")
        if not isinstance(cid, str) or not validate_c2.CONFIG_ID_RE.match(cid) or not cid.startswith(f"{method}-"):
            problems.append(f"method_config_id {cid!r} must be <method>-<description>-v<N>")
        if method == "baseline" and "inputs" in m:
            problems.append(f"{cid}: the baseline takes no inputs")
        if method in methods.TRAINED_METHODS and m.get("inputs") not in data.INPUT_SETS:
            problems.append(f"{cid}: inputs must be one of {data.INPUT_SETS}")
    ids = [m.get("method_config_id") for m in configs]
    if len(set(map(str, ids))) != len(ids):
        problems.append("method_config_id values must be unique")
    trained = sorted({m["method"] for m in configs if m.get("method") in methods.TRAINED_METHODS})
    if not trained:
        return problems
    src = cfg.get("reliability_train_source")
    if src not in allowed_sources or src == "none":
        problems.append(f"reliability_train_source {src!r} is not an allowed source for trained methods "
                        f"{sorted(set(allowed_sources) - {'none'})}")
    elif src not in IMPLEMENTED_SOURCES:
        problems.append(f"reliability_train_source {src!r} is not implemented; this stage trains on "
                        f"{list(IMPLEMENTED_SOURCES)}")
    cv = cfg.get("cross_validation") if isinstance(cfg.get("cross_validation"), dict) else {}
    if not _is_int(cv.get("n_folds")) or cv["n_folds"] < 2:
        problems.append("cross_validation.n_folds must be an integer of at least 2")
    if not isinstance(cv.get("selection_metric"), str) or not cv["selection_metric"]:
        problems.append("cross_validation.selection_metric must name a scikit-learn scorer")
    seeds = cfg.get("seeds") if isinstance(cfg.get("seeds"), dict) else {}
    for name in ["folds"] + trained:
        if not _is_int(seeds.get(name)):
            problems.append(f"seeds.{name} must be an integer")
    for method in trained:
        block = cfg.get(method) if isinstance(cfg.get(method), dict) else {}
        if not isinstance(block.get("estimator"), dict):
            problems.append(f"{method}.estimator must be an object of estimator settings")
        grid = block.get("search_grid")
        if not isinstance(grid, dict) or not grid or not all(isinstance(v, list) and v for v in grid.values()):
            problems.append(f"{method}.search_grid must map each searched setting to a non-empty list of values")
    return problems


def _load_config(config_path, config_root):
    prob = cm.path_problem(config_path)
    if prob or not config_path.startswith("configs/reliability/") or not config_path.endswith(".json"):
        raise RunRefused(f"config must be a configs/reliability/....json path ({prob or config_path})")
    try:
        cfg = cm.load_json(cm.resolve_inside(config_root, config_path))
        allowed = cm.load_json(Path(config_root) / "configs" / "reliability" / "allowed_values.json")
    except (OSError, ValueError) as ex:
        raise RunRefused(f"cannot read the run config: {ex}") from None
    problems = config_problems(cfg, set(allowed.get("reliability_train_sources", [])))
    if problems:
        raise RunRefused("\n  ".join([f"run config {config_path} cannot be used:"] + problems))
    return cfg


# --- steps 2-3: inputs and training rows -------------------------------------------------------------
def _check_same_classifier(train, scored):
    """A predictor scores only predictions of the classifier (and category list) it was trained on."""
    if train.classifier_run_id != scored.classifier_run_id:
        raise RunRefused(f"training rows come from classifier run {train.classifier_run_id} but the scored "
                         f"photos from {scored.classifier_run_id}; both must come from the same classifier run")
    if train.category_list_id != scored.category_list_id:
        raise RunRefused(f"training run uses category list {train.category_list_id}, scored run "
                         f"{scored.category_list_id}")
    if train.logits.shape[1] != scored.logits.shape[1] or train.features.shape[1] != scored.features.shape[1]:
        raise RunRefused("training and scored runs have different logits or features widths")


def _check_c2_staged(csv_path, run_id, scored_id, data_root, config_root):
    """Contract-2 check of a scores file before its run is marked ok. The validator reads only run_id, stage
    and scored_inference_run_id from the run manifest, so it runs on a staged copy carrying those three."""
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)
        (staged / "reliability_scores.csv").write_bytes(Path(csv_path).read_bytes())
        cm.write_json(staged / "run_manifest.json",
                      {"run_id": run_id, "stage": "reliability", "scored_inference_run_id": scored_id})
        return validate_c2.validate(staged, data_root, config_root)


def _report_lines(rep, prefix=""):
    """Validator findings, one line per check id for warnings (they repeat per row), errors listed."""
    lines = []
    for check, n in sorted(Counter(c for c, _ in rep.warnings).items()):
        first = next(m for c, m in rep.warnings if c == check)
        lines.append(f"{prefix}WARN [{check}] {n} row(s), e.g. {first}")
    lines += [f"{prefix}ERROR [{c}] {m}" for c, m in rep.errors[:20]]
    if len(rep.errors) > 20:
        lines.append(f"{prefix}ERROR ... and {len(rep.errors) - 20} more")
    return lines


# --- the run ---------------------------------------------------------------------------------------
def reliability_run(scored_inference_run_id, training_inference_run_ids, data_root, config_path=DEFAULT_CONFIG,
                    config_root=cm.REPO_ROOT, out=None, **run_kw):
    """Run one reliability run (steps 1-5 above) and return its folder.

    Raises RunRefused before anything is written, and RunFailed when a check of the written output fails
    (the folder is kept, marked failed). run_kw goes to Run.start: tests inject git_info, now and rand."""
    out = out or sys.stdout
    config_root = Path(config_root)
    if not data_root or not Path(data_root).is_dir():
        raise RunRefused(f"data root {data_root!r} is not an existing folder")
    cfg = _load_config(config_path, config_root)
    configs = cfg["methods"]
    trained = [m for m in configs if m["method"] in methods.TRAINED_METHODS]
    training_ids = list(training_inference_run_ids)
    if trained:
        if len(training_ids) != 1:
            raise RunRefused(f"training source {cfg['reliability_train_source']} needs exactly one "
                             f"--training-inference-run (got {len(training_ids)})")
    elif training_ids:
        raise RunRefused("this config has no trained method configuration; give no --training-inference-run")

    try:
        scored = data.load_inference_run(data_root, scored_inference_run_id, config_root)
        train = None
        if trained:
            train = scored if training_ids[0] == scored.run_id else \
                data.load_inference_run(data_root, training_ids[0], config_root)
    except data.InputError as ex:
        raise RunRefused(str(ex)) from None
    team = [i for i, r in enumerate(scored.rows) if r["split"] in cm.TEAM_SPLITS]
    if not team:
        raise RunRefused(f"inference run {scored.run_id} has no team_dev or team_final photos to score")
    n_split = Counter(scored.rows[i]["split"] for i in team)
    print(f"INFO scoring {len(team)} team photos of {scored.run_id} "
          f"(team_dev {n_split['team_dev']}, team_final {n_split['team_final']})", file=out)

    inputs = [f"{data.run_folder(scored.run_id)}/{name}" for name in ("predictions.csv", "arrays.npz", "run_manifest.json")]
    upstream = [scored.run_id]
    summary = {}
    if trained:
        try:
            tt.check_provenance(train, tt.verify_classifier_run(data_root, train.classifier_run_id, config_root))
            train_idx, targets = tt.build_training_table(train)
        except tt.LeakageError as ex:
            raise RunRefused(f"training rows refused: {ex}") from None
        _check_same_classifier(train, scored)
        if importlib.util.find_spec("sklearn") is None:
            raise RunRefused("scikit-learn is not installed; the lr and mlp configurations need it")
        n_folds, fold_seed = cfg["cross_validation"]["n_folds"], cfg["seeds"]["folds"]
        try:
            folds = methods.make_folds(targets, n_folds, fold_seed)
        except ValueError as ex:
            raise RunRefused(str(ex)) from None
        rows_info = tt.describe(train, targets)
        print(f"INFO training rows from {train.run_id}: {rows_info['training_rows']} of {rows_info['gsd_test_rows']} "
              f"{tt.TRAIN_SPLIT} rows ({rows_info['gsd_test_out_of_list_rows_excluded']} out-of-list excluded); "
              f"{rows_info['correct_predictions']} correct, {rows_info['wrong_predictions']} wrong", file=out)
        if train.run_id != scored.run_id:
            inputs += [f"{data.run_folder(train.run_id)}/{name}" for name in ("predictions.csv", "arrays.npz", "run_manifest.json")]
        inputs.append(f"outputs/classifier/{train.classifier_run_id}/run_manifest.json")
        upstream = list(dict.fromkeys([scored.run_id, train.run_id, train.classifier_run_id]))
        summary = {"reliability_train_source": cfg["reliability_train_source"], "training_rows": rows_info,
                   "folds": {"n_folds": n_folds, "seed": fold_seed, "unit": "training row",
                             "grouped_by_physical_item": False, "note": methods.FOLDS_NOTE,
                             "assignment_sha256": hashlib.sha256(folds.astype("<i8").tobytes()).hexdigest()},
                   "configurations": []}

    try:
        run = rm.Run.start("reliability", config_path, data_root=data_root, seeds=cfg["seeds"] if trained else {},
                           device="cpu", repo_root=config_root, scored_inference_run_id=scored.run_id,
                           training_inference_run_ids=[train.run_id] if trained else [],
                           upstream_run_ids=upstream, **run_kw)
    except ValueError as ex:
        raise RunRefused(str(ex)) from None
    with run:
        rows, outputs = [], ["reliability_scores.csv"]
        for m in configs:
            if m["method"] == "baseline":
                texts, source = methods.baseline_scores(scored, team), "none"
            else:
                X = data.model_inputs(train, train_idx, m["inputs"])
                model, record = methods.fit_predictor(
                    m["method"], X, targets, folds, cfg[m["method"]]["estimator"], cfg[m["method"]]["search_grid"],
                    cfg["cross_validation"]["selection_metric"], cfg["seeds"][m["method"]])
                scores = methods.predict_scores(model, data.model_inputs(scored, team, m["inputs"]))
                texts, source = [repr(float(s)) for s in scores], cfg["reliability_train_source"]
                (run.dir / "models").mkdir(exist_ok=True)
                import joblib
                joblib.dump(model, run.dir / "models" / f"{m['method_config_id']}.joblib")
                outputs.append(f"models/{m['method_config_id']}.joblib")
                summary["configurations"].append({"method_config_id": m["method_config_id"], "method": m["method"],
                                                  "inputs": m["inputs"], "input_width": int(X.shape[1]),
                                                  "seed": cfg["seeds"][m["method"]],
                                                  "estimator": cfg[m["method"]]["estimator"], **record})
                print(f"INFO {m['method_config_id']}: selected {record['selected_params']}, mean "
                      f"{record['selection_metric']} over {n_folds} folds {record['selected_mean_cv_score']:.4f}"
                      + (f"; {record['convergence_warnings']} convergence warning(s)"
                         if record["convergence_warnings"] else ""), file=out)
            rows += [{"reliability_run_id": run.run_id, "inference_run_id": scored.run_id,
                      "classifier_run_id": scored.rows[i]["classifier_run_id"], "image_id": scored.rows[i]["image_id"],
                      "split": scored.rows[i]["split"], "method": m["method"], "method_config_id": m["method_config_id"],
                      "reliability_train_source": source, "score": text, "diagnostic": "false"}
                     for i, text in zip(team, texts)]
        cm.write_csv(run.dir / "reliability_scores.csv", C2_COLS, rows)
        if trained:
            cm.write_json(run.dir / "training_summary.json", summary)
            outputs.insert(1, "training_summary.json")
        for rel in inputs:
            run.add_input(rel)
        for name in outputs:
            run.add_output(name)
        staged = _check_c2_staged(run.dir / "reliability_scores.csv", run.run_id, scored.run_id, data_root, config_root)
        if staged.errors:
            raise RunFailed("reliability_scores.csv fails the contract-2 check (run marked failed):\n"
                            + "\n".join(_report_lines(staged, "  ")))

    rep2 = validate_c2.validate(run.dir, data_root, config_root)
    manifest_path = run.dir / "run_manifest.json"
    rep4 = check_manifest(cm.load_json(manifest_path), data_root, manifest_path)
    for line in _report_lines(rep2) + _report_lines(rep4):
        print(line, file=out)
    if rep2.errors or rep4.errors:
        raise RunFailed("the finished run folder fails the contract-2 or contract-4 check")
    rel_dir = run.dir.relative_to(Path(data_root).resolve()).as_posix()
    print(f"INFO {len(rows)} scores: {len(configs)} configuration(s) x {len(team)} photos", file=out)
    print(f"RESULT: OK {rel_dir}/reliability_scores.csv", file=out)
    return run.dir


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scored-inference-run", required=True, metavar="INF_RUN_ID",
                    help="inference run whose team_dev and team_final photos are scored")
    ap.add_argument("--training-inference-run", action="append", default=[], metavar="INF_RUN_ID",
                    help="inference run that provides the training rows (gsd_test); "
                         "not given for a baseline-only config")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help=f"run config, relative to the config root (default: {DEFAULT_CONFIG})")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"), help="default: $VG_DATA_ROOT")
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT),
                    help="folder holding configs/ (run config, category lists, allowed values); "
                         "default: this repository")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if not a.data_root:
        print("ERROR [REL.data_root] --data-root not given and VG_DATA_ROOT is not set\nRESULT: REFUSED")
        return 1
    try:
        reliability_run(a.scored_inference_run, a.training_inference_run, a.data_root, a.config, a.config_root)
    except RunRefused as ex:
        print(f"ERROR [REL.refused] {ex}\nRESULT: REFUSED")
        return 1
    except RunFailed as ex:
        print(f"ERROR [REL.failed] {ex}\nRESULT: FAILED")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
