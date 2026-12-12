"""Evaluation run: one reliability run -> thresholds, metrics, the primary comparisons, prevalence curve and the
results package, in a new run folder VG_DATA_ROOT/outputs/evaluation/<eval_run_id>/ with run_manifest.json.

Usage: python src/evaluation/run_evaluation.py --reliability-run REL_RUN_ID
                                               [--config configs/evaluation/evaluation-v1.json]
                                               [--data-root DIR] [--config-root DIR] [--no-figures]

Steps, in order. Steps 1-2 refuse the run (exit 1) before anything is written or any run folder exists.
  1. Read the run config; refuse to start while any value in it is null or invalid.
  2. Load the reliability run and its scored inference run, joined, after both pass their contract checks (data).
     Every configuration in the primary comparisons must be present, with known development and final photos.
  3. In a new, write-once run folder: choose tau for each method configuration from known team_dev photos
     only (thresholds.choose_thresholds never receives a final photo) and write threshold_records.csv. No
     team_final photo is used before every threshold is recorded.
  4. Apply each tau once, unchanged, to team_final: the reporting set per group (reporting), the matched-coverage
     comparison, the three primary comparisons with approximate bootstrap intervals (comparisons) and the
     prevalence curve with its bands (prevalence).
  5. Write the results package (reporting.RESULT_FILES; the two figures unless --no-figures) and
     evaluation_summary.json, and check it: every results file exists and no table uses forbidden wording (a
     failure marks the run failed). Record every input and output in run_manifest.json, then check that the
     manifest passes the contract-4 check.
The unfamiliar groups come only from configs/collection/allowed_values.json (data.unfamiliar_map); the run config
may not carry a second map.
Exit 0 = a complete results package, written and checked; 1 = refused or failed; 3 (EXIT_INCOMPLETE) = written
and checked but not a complete results package. --no-figures is for synthetic or debugging runs only: the tables
are written and checked, but evaluation_summary.json records results_package_complete=false with the missing
figure files, the run prints RESULT: INCOMPLETE and exits 3, and evaluation.completeness (the check anything
downstream must use) rejects it, so it can never stand in for a complete results package. A run made from uncommitted code records git_dirty=true and is never used for final results."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # puts src/ on the path
from foundation import common as cm                                   # noqa: E402
from foundation import run_manifest as rm                             # noqa: E402
from foundation.c4_checks import check_manifest                       # noqa: E402
from evaluation import comparisons, completeness, data, figures, metrics, prevalence, reporting, thresholds  # noqa: E402

DEFAULT_CONFIG = "configs/evaluation/evaluation-v1.json"
SUMMARY = completeness.SUMMARY
EXIT_INCOMPLETE = completeness.EXIT_INCOMPLETE


class RunRefused(RuntimeError):
    """The run cannot start; nothing was written and no run folder was created."""


class RunFailed(RuntimeError):
    """The run started, but its output failed a check; the run folder is kept (marked failed when the results
    package fails its checks)."""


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


def config_problems(cfg):
    """Every reason the run config cannot be used, as messages; an empty list means it can run."""
    if not isinstance(cfg, dict):
        return ["the config must be a JSON object"]
    problems = [f"{p} is null (not chosen yet)" for p in _nulls(cfg)]
    if problems:
        return problems
    seeds = cfg.get("seeds") if isinstance(cfg.get("seeds"), dict) else {}
    for name in ("bootstrap", "prevalence_bands"):
        if not _is_int(seeds.get(name)):
            problems.append(f"seeds.{name} must be an integer")
    bands = cfg.get("prevalence_bands") if isinstance(cfg.get("prevalence_bands"), dict) else {}
    if not _is_int(bands.get("n_resamples")) or bands["n_resamples"] < 1:
        problems.append("prevalence_bands.n_resamples must be a positive integer")
    level = bands.get("level")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
        problems.append("prevalence_bands.level must be a number between 0 and 1")
    if "unfamiliar_strata" in cfg:
        problems.append(f"unfamiliar_strata is not read from the run config: the only unfamiliar map is "
                        f"{data.COLLECTION_ALLOWED} (src/collection/strata.py); remove it")
    return problems


def _load_config(config_path, config_root):
    prob = cm.path_problem(config_path)
    if prob or not config_path.startswith("configs/evaluation/") or not config_path.endswith(".json"):
        raise RunRefused(f"config must be a configs/evaluation/....json path ({prob or config_path})")
    try:
        cfg = cm.load_json(cm.resolve_inside(config_root, config_path))
    except (OSError, ValueError) as ex:
        raise RunRefused(f"cannot read the run config: {ex}") from None
    problems = config_problems(cfg)
    if problems:
        raise RunRefused("\n  ".join([f"run config {config_path} cannot be used:"] + problems))
    return cfg


# --- the run ---------------------------------------------------------------------------------------
def _forbidden_wording(run_dir, names):
    hits = []
    for name in names:
        text = (run_dir / name).read_text(encoding="utf-8").lower()
        hits += [f"{name}: {w!r}" for w in reporting.FORBIDDEN_WORDS if w in text]
    return hits


def evaluation_run(reliability_run_id, data_root, config_path=DEFAULT_CONFIG, config_root=cm.REPO_ROOT, out=None,
                   make_figures=True, **run_kw):
    """Run one evaluation run (steps 1-5 above) and return its folder.

    Raises RunRefused before anything is written, and RunFailed when a check of the written output fails.
    run_kw goes to Run.start: tests inject git_info, now and rand."""
    out = out or sys.stdout
    config_root = Path(config_root)
    if not data_root or not Path(data_root).is_dir():
        raise RunRefused(f"data root {data_root!r} is not an existing folder")
    cfg = _load_config(config_path, config_root)
    if make_figures and importlib.util.find_spec("matplotlib") is None:
        raise RunRefused("matplotlib is not installed; the two figures need it (--no-figures writes the tables only)")
    try:
        ev = data.load_evaluation_data(data_root, reliability_run_id, config_root)
    except data.InputError as ex:
        raise RunRefused(str(ex)) from None
    missing = [c for c in dict.fromkeys(c for pair in comparisons.PRIMARY_COMPARISONS for c in pair)
               if c not in ev.configs]
    if missing:
        raise RunRefused(f"reliability run {ev.reliability_run_id} lacks the primary-comparison configuration(s) "
                         f"{missing}")
    if not len(ev.dev.only("known")) or not len(ev.final.only("known")):
        raise RunRefused("the scored run needs known team_dev photos (thresholds) and known team_final photos")
    for check, n, first in ev.warnings:
        print(f"WARN [{check}] {n} row(s) in the inputs, e.g. {first}", file=out)
    upstream = [ev.reliability_run_id, ev.inference_run_id]
    try:
        run = rm.Run.start("evaluation", config_path, data_root=data_root, seeds=cfg["seeds"], device="cpu",
                           repo_root=config_root, upstream_run_ids=upstream, **run_kw)
    except ValueError as ex:
        raise RunRefused(str(ex)) from None

    with run:
        # step 3: thresholds from known development photos only, recorded before any final photo is used
        records = thresholds.choose_thresholds(ev)
        reporting.write_table(run.dir / reporting.THRESHOLD_RECORDS, reporting.threshold_record_rows(records),
                              run.run_id, upstream)
        for r in records.values():
            print(f"INFO {r.method_config_id}: tau {reporting.tau_text(r.tau)} ({r.branch}; development A={r.accepted}, "
                  f"E={r.errors}, N={r.n})", file=out)

        # step 4: apply each tau once to the final photos
        final = ev.final
        known = final.only("known")
        comps = comparisons.paired_item_bootstrap({c: known.scores[c] for c in ev.configs}, known.wrong, known.items,
                                                  comparisons.N_BOOTSTRAP, cfg["seeds"]["bootstrap"])
        auroc_ci = comparisons.paired_item_auroc({c: known.scores[c] for c in ev.configs}, known.wrong, known.items,
                                                 comparisons.N_BOOTSTRAP, cfg["seeds"]["bootstrap"])
        first_cid = next(iter(records))
        composition = prevalence.group_counts(final, records[first_cid].tau, first_cid)
        pis = prevalence.pi_grid(composition.pi_hat if composition.unfamiliar else None)
        bcfg = cfg["prevalence_bands"]
        bands = {"bands": prevalence.bootstrap_bands(final, records, pis, bcfg["n_resamples"], bcfg["level"],
                                                     cfg["seeds"]["prevalence_bands"]),
                 "n_resamples": bcfg["n_resamples"], "level": bcfg["level"], "seed": cfg["seeds"]["prevalence_bands"]}

        # step 5: the results package
        tables = reporting.reporting_tables(ev, records, comps, bands, auroc_ci)
        written = [reporting.THRESHOLD_RECORDS] + reporting.write_results_package(run.dir, tables, run.run_id, upstream)
        provenance = f"eval run {run.run_id}; upstream runs {', '.join(upstream)}"
        figure_files = []
        if make_figures:
            curves = {c: metrics.risk_coverage_curve(known.scores[c], known.wrong) for c in ev.configs}
            figures.risk_coverage_figure(curves, run.dir / "fig_risk_coverage_known.png", provenance)
            pcurves = {}
            for c, r in records.items():
                g = prevalence.group_counts(final, r.tau, c)
                pcurves[c] = prevalence.prevalence_curve(g.c_k, g.a_k, g.a_u, pis)
            note = reporting.PREVALENCE_CAPTION_NOTE + ("" if composition.unfamiliar else
                                                       f"; {reporting.NO_UNFAMILIAR_NOTE}")
            figures.prevalence_figure(pcurves, bands["bands"], composition.pi_hat if composition.unfamiliar else None,
                                      run.dir / "fig_prevalence_sensitivity.png", provenance, note)
            figure_files = ["fig_risk_coverage_known.png", "fig_prevalence_sensitivity.png"]
        summary = {
            "eval_run_id": run.run_id, "upstream_run_ids": upstream, "classifier_run_id": ev.classifier_run_id,
            "method_configurations": ev.configs,
            "photos": {"team_dev": {"all": len(ev.dev), "known": len(ev.dev.only("known"))},
                       "team_final": {g: len(final.only(g)) for g in data.STRATA} | {"all": len(final)}},
            "pi_hat": composition.pi_hat if composition.unfamiliar else None,
            "q_hat": composition.q_hat if composition.unfamiliar else None,
            "bootstrap": {"n_resamples": comparisons.N_BOOTSTRAP, "level": comparisons.CI_LEVEL,
                          "seed": cfg["seeds"]["bootstrap"]},
            "prevalence_bands": {k: bands[k] for k in ("n_resamples", "level", "seed")},
            "input_contract_warnings": [{"check": c, "rows": n, "example": m} for c, n, m in ev.warnings],
            "figures": figure_files or "not drawn (--no-figures)",
            "results_package_complete": bool(make_figures),
            "missing_result_files": [] if make_figures else
            [n for names in reporting.RESULT_FILES.values() for n in names if n.endswith(".png")],
        }
        cm.write_json(run.dir / SUMMARY, summary)
        for rel in ev.inputs:
            run.add_input(rel)
        for name in written + figure_files + [SUMMARY]:
            run.add_output(name)
        # results files present and wording rules kept; raising here marks the run failed
        expected = [n for names in reporting.RESULT_FILES.values() for n in names
                    if make_figures or not n.endswith(".png")]
        absent = [n for n in expected if not (run.dir / n).is_file()]
        wording = _forbidden_wording(run.dir, [n for n in expected if n.endswith(".csv")])
        if absent or wording:
            raise RunFailed("the results package fails its checks (run marked failed): "
                            + "; ".join(([f"missing {absent}"] if absent else []) + wording))

    manifest_path = run.dir / "run_manifest.json"
    rep = check_manifest(cm.load_json(manifest_path), data_root, manifest_path)
    for c, m in rep.errors:
        print(f"ERROR [{c}] {m}", file=out)
    if rep.errors:
        raise RunFailed(f"run_manifest.json fails the contract-4 check ({len(rep.errors)} error(s))")
    rel_dir = run.dir.relative_to(Path(data_root).resolve()).as_posix()
    print(f"INFO {len(written)} tables" + (f" and {len(figure_files)} figures" if figure_files else "")
          + f"; {comparisons.N_BOOTSTRAP} bootstrap resamples", file=out)
    missing = completeness.problems(run.dir)
    for m in missing:
        print(f"INCOMPLETE [EVAL.results_package] {m}", file=out)
    if not missing:
        print(f"RESULT: OK {rel_dir}", file=out)
    else:
        print(f"RESULT: INCOMPLETE {rel_dir} (" + ("--no-figures: tables only, R1 and R6 figures missing; " if
              not make_figures else "") + "not a complete results package; exit 3)", file=out)
    return run.dir


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reliability-run", required=True, metavar="REL_RUN_ID",
                    help="reliability run to evaluate (its scored inference run is read from its manifest)")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help=f"run config, relative to the config root (default: {DEFAULT_CONFIG})")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"), help="default: $VG_DATA_ROOT")
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT),
                    help="folder holding configs/ (run config, category lists, allowed values); "
                         "default: this repository")
    ap.add_argument("--no-figures", action="store_true",
                    help="synthetic or debugging runs only: write the tables only (no plotting library needed); the "
                         "run is not a complete results package and exits 3")
    return ap.parse_args(argv)


def run(args):
    """Execute one evaluation run and return the exit status."""
    if not args.data_root:
        print("ERROR [EVAL.data_root] --data-root not given and VG_DATA_ROOT is not set\nRESULT: REFUSED")
        return 1
    try:
        run_dir = evaluation_run(args.reliability_run, args.data_root, args.config, args.config_root,
                                 make_figures=not args.no_figures)
    except RunRefused as ex:
        print(f"ERROR [EVAL.refused] {ex}\nRESULT: REFUSED")
        return 1
    except RunFailed as ex:
        print(f"ERROR [EVAL.failed] {ex}\nRESULT: FAILED")
        return 1
    return EXIT_INCOMPLETE if completeness.problems(run_dir) else 0


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
