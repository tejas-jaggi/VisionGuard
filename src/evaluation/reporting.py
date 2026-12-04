"""Reporting tables and the results package.

Reporting set, for each method configuration at its own development-chosen tau:
  * the threshold record: tau, the branch taken, and the development A and E;
  * final coverage, selective risk, A and E for known, grocery-unfamiliar, out-of-domain and all photos; the
    all-photo row uses the final set's actual composition and appears only alongside the separate groups;
  * the literal-target line: whether all-photo coverage >= 80% and selective accuracy >= 95%, with the same
    integer tests as threshold selection;
  * the number of errors among known final photos;
  * the matched-coverage comparison, carrying MATCHED_COVERAGE_LABEL;
  * every photo whose label_kind differs from label_kind_at_collection (an empty table when there are none).
Tables that report known-photo coverage carry KNOWN_COVERAGE_CAVEAT, and the prevalence figure's caption carries
PREVALENCE_CAPTION_NOTE. Every rate is shown with its count, e.g. 160/200. The primary comparisons are reported
as differences with approximate intervals (see comparisons.py): never as "significant", "not significant" or
"equivalent".

Results package: the files in RESULT_FILES, written to the evaluation run folder under exactly these names. Each
records the evaluation run ID and that run's upstream run IDs. The keys are the item IDs of the report's figure
and table request list."""

MATCHED_COVERAGE_LABEL = "secondary analytical comparison, not an independently selected deployment operating point"
KNOWN_COVERAGE_CAVEAT = "80% coverage of known-category photos does not show that the 80%-of-all-photos target was met"
PREVALENCE_CAPTION_NOTE = "the prevalence curve is a sensitivity analysis, not an estimate of real-world prevalence"
FORBIDDEN_WORDS = ("significant", "equivalent")
RESULT_FILES = {
    "R1": ("fig_risk_coverage_known.png",),
    "R2": ("table_aurc.csv",),
    "R3": ("table_auroc.csv",),
    "R4": ("table_thresholds.csv",),
    "R5": ("table_literal_target.csv",),
    "R6": ("fig_prevalence_sensitivity.png", "table_prevalence_sensitivity.csv"),
    "R7": ("table_matched_coverage.csv",),
    "R8": ("table_label_kind_changes.csv",),
}


def reporting_tables(data, records, comparisons, curve):
    """Build every reporting table as a list of rows (dicts)."""
    raise NotImplementedError("not implemented yet")


def write_results_package(run, tables, upstream_run_ids):
    """Write each table in RESULT_FILES into the evaluation run folder and register it with the run manifest."""
    raise NotImplementedError("not implemented yet")
