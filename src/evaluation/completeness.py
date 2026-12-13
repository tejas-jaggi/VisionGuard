"""Is an evaluation run folder a complete results package?

The one completeness check for evaluation runs. run_evaluation uses it to choose its result (RESULT: OK and exit 0
only for a complete package; RESULT: INCOMPLETE and exit 3 otherwise), and anything downstream - the report, a
readiness check - must use it before treating an evaluation run as final results. A run is complete only when:
  * run_manifest.json records an evaluation run with status "ok";
  * evaluation_summary.json records results_package_complete=true and no missing result files;
  * every file in reporting.RESULT_FILES (tables and the two required figures) exists in the folder and is
    recorded as an output in run_manifest.json.
A --no-figures run therefore never passes. This check does not replace the contract-4 manifest check or the
git_dirty rule for final results (a run from uncommitted code is never used for final results).

Usage: python src/evaluation/completeness.py RUN_DIR
Exit 0 = complete; 3 = incomplete (each problem listed); 1 = not a readable evaluation run folder."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # puts src/ on the path
from evaluation import reporting                                      # noqa: E402

EXIT_INCOMPLETE = 3
SUMMARY = "evaluation_summary.json"
MANIFEST = "run_manifest.json"
REQUIRED_FILES = tuple(n for names in reporting.RESULT_FILES.values() for n in names)


class NotAnEvaluationRun(ValueError):
    """The folder has no readable evaluation run_manifest.json and evaluation_summary.json."""


def _load(run_dir, name):
    try:
        value = json.loads((run_dir / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        raise NotAnEvaluationRun(f"{name} cannot be read in {run_dir}: {ex}") from None
    if not isinstance(value, dict):
        raise NotAnEvaluationRun(f"{name} in {run_dir} is not a JSON object")
    return value


def problems(run_dir):
    """Every reason the run folder is not a complete results package ([] = complete).

    Raises NotAnEvaluationRun when the manifest or the summary cannot be read."""
    run_dir = Path(run_dir)
    manifest, summary = _load(run_dir, MANIFEST), _load(run_dir, SUMMARY)
    found = []
    if manifest.get("stage") != "evaluation":
        found.append(f"run_manifest.json records stage {manifest.get('stage')!r}, not 'evaluation'")
    if manifest.get("status") != "ok":
        found.append(f"the run's status is {manifest.get('status')!r} (failed or unfinished), not 'ok'")
    if summary.get("results_package_complete") is not True:
        found.append("evaluation_summary.json does not record results_package_complete=true")
    if summary.get("missing_result_files"):
        found.append(f"evaluation_summary.json lists missing result files: {summary['missing_result_files']}")
    absent = [n for n in REQUIRED_FILES if not (run_dir / n).is_file()]
    if absent:
        found.append(f"required result files are absent: {absent}")
    outputs = manifest.get("outputs") if isinstance(manifest.get("outputs"), list) else []
    recorded = {e["path"].rsplit("/", 1)[-1] for e in outputs if isinstance(e, dict) and isinstance(e.get("path"), str)}
    unrecorded = [n for n in REQUIRED_FILES if n not in recorded and n not in absent]
    if unrecorded:
        found.append(f"result files not recorded as outputs in run_manifest.json: {unrecorded}")
    return found


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 1
    try:
        found = problems(argv[0])
    except NotAnEvaluationRun as ex:
        print(f"ERROR [EVAL.not_a_run] {ex}\nRESULT: REFUSED")
        return 1
    for p in found:
        print(f"INCOMPLETE [EVAL.results_package] {p}")
    print("RESULT: COMPLETE" if not found else "RESULT: INCOMPLETE (not a complete results package; never use it "
                                               "as final results)")
    return 0 if not found else EXIT_INCOMPLETE


if __name__ == "__main__":
    sys.exit(main())
