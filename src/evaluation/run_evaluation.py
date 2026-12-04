"""Evaluation run: one reliability run -> thresholds, metrics, the primary comparisons, prevalence curve and the
results package, in a new run folder VG_DATA_ROOT/outputs/evaluation/<eval_run_id>/ with run_manifest.json.

Usage: python src/evaluation/run_evaluation.py --reliability-run REL_RUN_ID
                                               [--config configs/evaluation/evaluation-v1.json]
                                               [--data-root DIR] [--config-root DIR]

Steps, in order:
  1. Read the run config; refuse to start while any value in it is null.
  2. Load the reliability run and its scored inference run, joined, after both pass their validators (data).
  3. For each method configuration, choose tau on known team_dev photos only and record it (thresholds).
     No team_final row is read before every threshold is recorded.
  4. Apply each tau once to team_final; compute the metrics per stratum (metrics), the matched-coverage
     comparison (thresholds), the three primary comparisons with approximate bootstrap intervals
     (comparisons) and the prevalence curve (prevalence).
  5. Write the results package (reporting, figures) through the run-manifest helper, with upstream_run_ids
     naming the reliability run and its inference run.
Exit 0 = run written; 1 = refused or failed. A run made from uncommitted code records git_dirty=true and is
never used for final results."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # puts src/ on the path
from foundation import common as cm                                   # noqa: E402

DEFAULT_CONFIG = "configs/evaluation/evaluation-v1.json"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reliability-run", required=True, metavar="REL_RUN_ID",
                    help="reliability run to evaluate (its scored inference run is read from its manifest)")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help=f"run config, relative to the repository (default: {DEFAULT_CONFIG})")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"), help="default: $VG_DATA_ROOT")
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT),
                    help="folder holding configs/ (category lists, allowed values); default: this repository")
    return ap.parse_args(argv)


def run(args):
    """Execute one evaluation run (steps 1-5 above) and return the exit status."""
    print("ERROR: the evaluation run is not implemented yet", file=sys.stderr)
    return 1


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
