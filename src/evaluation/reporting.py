"""Reporting tables and the results package.

Reporting set, for each method configuration at its own development-chosen tau:
  * the threshold record: tau, the branch taken, and the development A and E;
  * final coverage, selective risk, A and E for known, grocery-unfamiliar, out-of-domain and all photos; the
    all-photo row uses the final set's actual composition and appears only alongside the separate groups;
  * the literal-target line: whether all-photo coverage >= 80% and selective accuracy >= 95%, with the same
    integer tests as threshold selection;
  * the number of errors among known final photos;
  * the matched-coverage comparison, carrying MATCHED_COVERAGE_LABEL;
  * every photo whose label_kind differs from label_kind_at_collection (a single note row when there are none).
Tables that report known-photo coverage carry KNOWN_COVERAGE_CAVEAT, and the prevalence figure's caption carries
PREVALENCE_CAPTION_NOTE. Every rate is shown with its count, e.g. 160/200; an undefined rate is written NaN. The
primary comparisons are reported as differences with approximate intervals (see comparisons.py): never as
"significant", "not significant" or "equivalent".

Results package: the files in RESULT_FILES, written to the evaluation run folder under exactly these names. Every
row of every table starts with the evaluation run ID and that run's upstream run IDs; the figures carry them in
their caption and image metadata. The keys are the item IDs of the report's figure and table request list."""
import math

from evaluation import comparisons, data as edata, metrics, prevalence, thresholds
from foundation import common as cm

MATCHED_COVERAGE_LABEL = "secondary analytical comparison, not an independently selected deployment operating point"
KNOWN_COVERAGE_CAVEAT = "80% coverage of known-category photos does not show that the 80%-of-all-photos target was met"
PREVALENCE_CAPTION_NOTE = "the prevalence curve is a sensitivity analysis, not an estimate of real-world prevalence"
FORBIDDEN_WORDS = ("significant", "equivalent")
BAND_LABEL = "pointwise, approximate"                 # the R6 bands (FIGURE_REQUESTS.md)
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
THRESHOLD_RECORDS = "threshold_records.csv"
PROVENANCE = ["eval_run_id", "upstream_run_ids"]
GROUP_ORDER = edata.STRATA + (edata.ALL,)
NO_UNFAMILIAR_NOTE = "no unfamiliar final photos: the curve is given at pi = 0 only"
NO_CHANGES_NOTE = "no team photo's label_kind differs from label_kind_at_collection"


# --- formatting ----------------------------------------------------------------------------------------
def num(x, digits=4):
    """A rate or difference for a table: fixed decimals; NaN (undefined) written as NaN."""
    return "NaN" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def tau_text(tau):
    """A threshold at full precision ('inf' = accept none), so it can be re-applied exactly."""
    return "inf" if tau == thresholds.ACCEPT_NONE else repr(float(tau))


def ratio(a, b):
    """A count shown with its total, e.g. 160/200."""
    return f"{a}/{b}"


def yes_no(flag):
    return "yes" if flag else "no"


# --- tables ------------------------------------------------------------------------------------------------
def threshold_record_rows(records):
    """threshold_records.csv: the development decisions, written before any final photo is used."""
    cols = ["method", "method_config_id", "tau", "branch", "dev_known_photos", "dev_accepted", "dev_accepted_errors",
            "dev_coverage", "dev_coverage_count", "dev_selective_risk", "dev_selective_risk_count"]
    rows = [{"method": r.method, "method_config_id": r.method_config_id, "tau": tau_text(r.tau), "branch": r.branch,
             "dev_known_photos": r.n, "dev_accepted": r.accepted, "dev_accepted_errors": r.errors,
             "dev_coverage": num(metrics.coverage(r.accepted, r.n)), "dev_coverage_count": ratio(r.accepted, r.n),
             "dev_selective_risk": num(metrics.selective_risk(r.errors, r.accepted)),
             "dev_selective_risk_count": ratio(r.errors, r.accepted)} for r in records.values()]
    return cols, rows


def _group_rows(final, cid):
    """[(group, SplitData)] in GROUP_ORDER; the all-photo group last, at the actual composition."""
    return [(g, final.only(g)) for g in edata.STRATA] + [(edata.ALL, final)]


def _composition(final):
    n = len(final)
    parts = [f"{g.replace('_', '-')} {ratio(int((final.strata == g).sum()), n)}" for g in edata.STRATA]
    return "all final photos at the actual composition: " + ", ".join(parts)


def thresholds_table(final, records):
    """R4: each configuration's tau and branch, and its final results per group."""
    cols = ["method", "method_config_id", "tau", "branch", "dev_known_photos", "dev_accepted", "dev_accepted_errors",
            "group", "final_photos", "final_wrong_predictions", "final_accepted", "final_accepted_errors",
            "coverage", "coverage_count", "selective_risk", "selective_risk_count", "selective_accuracy",
            "selective_accuracy_count", "note"]
    rows = []
    for cid, r in records.items():
        for group, part in _group_rows(final, cid):
            n, a, e = metrics.counts_at(r.tau, part.scores[cid], part.wrong)
            note = KNOWN_COVERAGE_CAVEAT if group == "known" else _composition(final) if group == edata.ALL else ""
            rows.append({"method": r.method, "method_config_id": cid, "tau": tau_text(r.tau), "branch": r.branch,
                         "dev_known_photos": r.n, "dev_accepted": r.accepted, "dev_accepted_errors": r.errors,
                         "group": group, "final_photos": n, "final_wrong_predictions": int(part.wrong.sum()),
                         "final_accepted": a, "final_accepted_errors": e,
                         "coverage": num(metrics.coverage(a, n)), "coverage_count": ratio(a, n),
                         "selective_risk": num(metrics.selective_risk(e, a)), "selective_risk_count": ratio(e, a),
                         "selective_accuracy": num(metrics.selective_accuracy(e, a)),
                         "selective_accuracy_count": ratio(a - e, a), "note": note})
    return cols, rows


def literal_target_table(final, records):
    """R5: whether all-photo coverage >= 80% and selective accuracy >= 95%, by the integer tests."""
    cols = ["method", "method_config_id", "tau", "final_photos", "final_accepted", "final_accepted_errors",
            "coverage", "coverage_count", "selective_accuracy", "selective_accuracy_count", "coverage_at_least_80",
            "accuracy_at_least_95", "literal_target_met", "note"]
    rows = []
    for cid, r in records.items():
        n, a, e = metrics.counts_at(r.tau, final.scores[cid], final.wrong)
        cov_ok, acc_ok = thresholds.coverage_ok(a, n), thresholds.risk_ok(e, a)
        rows.append({"method": r.method, "method_config_id": cid, "tau": tau_text(r.tau), "final_photos": n,
                     "final_accepted": a, "final_accepted_errors": e, "coverage": num(metrics.coverage(a, n)),
                     "coverage_count": ratio(a, n), "selective_accuracy": num(metrics.selective_accuracy(e, a)),
                     "selective_accuracy_count": ratio(a - e, a), "coverage_at_least_80": yes_no(cov_ok),
                     "accuracy_at_least_95": yes_no(acc_ok), "literal_target_met": yes_no(cov_ok and acc_ok),
                     "note": _composition(final)})
    return cols, rows


def aurc_table(final, configs, comps):
    """R2: AURC per configuration on known final photos, then the three primary comparisons."""
    cols = ["row", "method_config_id", "compared_with", "value", "ci_low", "ci_high", "ci_level", "n_resamples",
            "seed", "known_final_photos", "known_final_items", "known_final_errors", "items_with_errors",
            "zero_error_resamples", "zero_error_resamples_count", "undefined_auroc_resamples",
            "undefined_auroc_resamples_count", "note"]
    known = final.only("known")
    rows = [{"row": "aurc", "method_config_id": cid, "value": num(metrics.aurc(known.scores[cid], known.wrong), 5),
             "known_final_photos": len(known), "known_final_items": len(set(known.items)),
             "known_final_errors": int(known.wrong.sum()), "items_with_errors": len(set(known.items[known.wrong])),
             "note": "known final photos; lower is better"} for cid in configs]
    for c in comps:
        note = comparisons.INTERVAL_CAVEAT + (f"; {comparisons.INTERVAL_INCLUDES_ZERO}" if c.includes_zero else "")
        rows.append({"row": "delta_aurc", "method_config_id": c.first, "compared_with": c.second,
                     "value": num(c.delta, 5), "ci_low": num(c.low, 5), "ci_high": num(c.high, 5),
                     "ci_level": num(c.level, 2), "n_resamples": c.n_resamples, "seed": c.seed,
                     "known_final_photos": c.photos, "known_final_items": c.items,
                     "known_final_errors": c.known_final_errors, "items_with_errors": c.items_with_errors,
                     "zero_error_resamples": num(c.zero_error_resamples / c.n_resamples),
                     "zero_error_resamples_count": ratio(c.zero_error_resamples, c.n_resamples),
                     "undefined_auroc_resamples": num(c.undefined_auroc_resamples / c.n_resamples),
                     "undefined_auroc_resamples_count": ratio(c.undefined_auroc_resamples, c.n_resamples),
                     "note": "delta = AURC(method_config_id) - AURC(compared_with); negative favours "
                             f"method_config_id; {note}"})
    return cols, rows


def auroc_table(final, configs, auroc_ci):
    """R3: error-detection AUROC on known final photos with its approximate paired item-bootstrap interval
    (comparisons.paired_item_auroc); known-vs-unfamiliar AUROC on all final photos (descriptive, no interval)."""
    cols = ["auroc", "method_config_id", "population", "value", "ci_low", "ci_high", "ci_level", "n_resamples",
            "seed", "undefined_resamples", "undefined_resamples_count", "positives", "negatives", "note"]
    known, is_known = final.only("known"), final.strata == "known"
    rows = []
    for cid in configs:
        ci = auroc_ci[cid]
        rows.append({"auroc": "error_detection", "method_config_id": cid, "population": "known final photos",
                     "value": num(ci.value), "ci_low": num(ci.low), "ci_high": num(ci.high),
                     "ci_level": num(ci.level, 2), "n_resamples": ci.n_resamples, "seed": ci.seed,
                     "undefined_resamples": num(ci.undefined_resamples / ci.n_resamples),
                     "undefined_resamples_count": ratio(ci.undefined_resamples, ci.n_resamples),
                     "positives": int((~known.wrong).sum()), "negatives": int(known.wrong.sum()),
                     "note": "positive = correct prediction; ties count 1/2; NaN without both classes (here: "
                             + ("undefined, no correct or no wrong prediction" if math.isnan(ci.value) else "defined")
                             + "); paired physical-item bootstrap, interval over the resamples where AUROC is "
                               f"defined; {comparisons.INTERVAL_CAVEAT}"})
        rows.append({"auroc": "known_vs_unfamiliar", "method_config_id": cid, "population": "all final photos",
                     "value": num(metrics.auroc(final.scores[cid], is_known)), "positives": int(is_known.sum()),
                     "negatives": int((~is_known).sum()),
                     "note": "descriptive; positive = known photo; ties count 1/2; NaN without both classes"})
    return cols, rows


def matched_coverage_table(final, records):
    """R7: each configuration at the highest tau with >= 80% coverage of known final photos."""
    cols = ["method", "method_config_id", "matched_tau", "known_final_photos", "accepted", "accepted_errors",
            "coverage", "coverage_count", "selective_accuracy", "selective_accuracy_count", "selective_risk",
            "selective_risk_count", "label", "note"]
    known, rows = final.only("known"), []
    for cid, r in records.items():
        m = thresholds.matched_coverage_threshold(known.scores[cid], known.wrong)
        rows.append({"method": r.method, "method_config_id": cid, "matched_tau": tau_text(m.tau),
                     "known_final_photos": m.n, "accepted": m.accepted, "accepted_errors": m.errors,
                     "coverage": num(metrics.coverage(m.accepted, m.n)), "coverage_count": ratio(m.accepted, m.n),
                     "selective_accuracy": num(metrics.selective_accuracy(m.errors, m.accepted)),
                     "selective_accuracy_count": ratio(m.accepted - m.errors, m.accepted),
                     "selective_risk": num(metrics.selective_risk(m.errors, m.accepted)),
                     "selective_risk_count": ratio(m.errors, m.accepted),
                     "label": MATCHED_COVERAGE_LABEL, "note": KNOWN_COVERAGE_CAVEAT})
    return cols, rows


def prevalence_table(final, records, bands):
    """R6 (table): each configuration's curve over pi with its pointwise bands; pi_hat marked."""
    cols = ["method", "method_config_id", "tau", "pi", "actual_share", "coverage", "coverage_low", "coverage_high",
            "selective_accuracy", "selective_accuracy_low", "selective_accuracy_high", "undefined_accuracy_resamples",
            "band_level", "band_resamples", "band_seed", "known_accepted_count", "known_accepted_correct_count",
            "unfamiliar_accepted_count", "pi_hat", "q_hat", "note"]
    rows = []
    for cid, r in records.items():
        g, b = prevalence.group_counts(final, r.tau, cid), bands["bands"][cid]
        note = (f"bands: {BAND_LABEL}; " + PREVALENCE_CAPTION_NOTE
                + ("" if g.unfamiliar else f"; {NO_UNFAMILIAR_NOTE}"))
        by_pi = {pi: j for j, pi in enumerate(b.pis)}
        for pi, cov, acc in prevalence.prevalence_curve(g.c_k, g.a_k, g.a_u, b.pis):
            j = by_pi[pi]
            rows.append({"method": r.method, "method_config_id": cid, "tau": tau_text(r.tau), "pi": num(pi, 6),
                         "actual_share": yes_no(pi == g.pi_hat), "coverage": num(cov),
                         "coverage_low": num(float(b.coverage_low[j])), "coverage_high": num(float(b.coverage_high[j])),
                         "selective_accuracy": num(acc), "selective_accuracy_low": num(float(b.accuracy_low[j])),
                         "selective_accuracy_high": num(float(b.accuracy_high[j])),
                         "undefined_accuracy_resamples": ratio(int(b.undefined_accuracy[j]), bands["n_resamples"]),
                         "band_level": num(bands["level"], 2), "band_resamples": bands["n_resamples"],
                         "band_seed": bands["seed"], "known_accepted_count": ratio(g.known_accepted, g.known),
                         "known_accepted_correct_count": ratio(g.known_accepted_correct, g.known),
                         "unfamiliar_accepted_count": ratio(g.unfamiliar_accepted, g.unfamiliar),
                         "pi_hat": num(g.pi_hat, 6), "q_hat": num(g.q_hat, 6), "note": note})
    return cols, rows


def label_kind_changes_table(changes):
    """R8: team photos whose label_kind differs from label_kind_at_collection; one note row when none."""
    cols = ["image_id", "physical_item_id", "split", "true_label", "category_list_id_at_collection",
            "label_kind_at_collection", "category_list_id", "label_kind", "note"]
    rows = [{"image_id": p.image_id, "physical_item_id": p.physical_item_id, "split": p.split,
             "true_label": p.true_label, "category_list_id_at_collection": p.category_list_id_at_collection,
             "label_kind_at_collection": p.label_kind_at_collection, "category_list_id": p.category_list_id,
             "label_kind": p.label_kind, "note": ""} for p in changes]
    return cols, rows or [{"note": NO_CHANGES_NOTE}]


def reporting_tables(ev, records, comps, bands, auroc_ci):
    """Every table of the results package: {file name: (columns, rows)}."""
    final = ev.final
    return {"table_aurc.csv": aurc_table(final, ev.configs, comps),
            "table_auroc.csv": auroc_table(final, ev.configs, auroc_ci),
            "table_thresholds.csv": thresholds_table(final, records),
            "table_literal_target.csv": literal_target_table(final, records),
            "table_prevalence_sensitivity.csv": prevalence_table(final, records, bands),
            "table_matched_coverage.csv": matched_coverage_table(final, records),
            "table_label_kind_changes.csv": label_kind_changes_table(ev.label_kind_changes)}


def write_table(path, table, eval_run_id, upstream_run_ids):
    """Write one table, every row starting with the evaluation run ID and its upstream run IDs."""
    cols, rows = table
    prov = {"eval_run_id": eval_run_id, "upstream_run_ids": ";".join(upstream_run_ids)}
    cm.write_csv(path, PROVENANCE + cols, [{**prov, **{c: r.get(c, "") for c in cols}} for r in rows])


def write_results_package(run_dir, tables, eval_run_id, upstream_run_ids):
    """Write each table into the evaluation run folder; return the file names written."""
    for name, table in tables.items():
        write_table(run_dir / name, table, eval_run_id, upstream_run_ids)
    return list(tables)
