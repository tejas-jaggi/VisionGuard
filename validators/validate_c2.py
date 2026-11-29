"""Contract-2 validator: reliability_scores.csv + the reliability run manifest, joined to contract 1.

Usage: python validators/validate_c2.py REL_RUN_DIR [--data-root DIR] [--config-root DIR]
The scored contract-1 file is read from DATA_ROOT/outputs/inference/<scored_inference_run_id>/predictions.csv.
Exit 0 = pass (warnings allowed), 1 = fail. Inputs are never modified."""
import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foundation import common as cm                    # noqa: E402

COLS = cm.contract_columns("c2_reliability_scores", "reliability_scores.csv")
C1_COLS = cm.contract_columns("c1_predictions", "predictions.csv")
METHODS = ("baseline", "lr", "mlp")
CONFIG_ID_RE = re.compile(r"^(baseline|lr|mlp)-[a-z0-9]+(-[a-z0-9]+)*-v[1-9][0-9]*$")
PENDING_TEXT = "[Pending TA]: not for final results until approved"


def validate(rel_dir, data_root, config_root):
    rep = cm.Report()
    rel_dir = Path(rel_dir)
    rows = cm.read_csv(rel_dir / "reliability_scores.csv", COLS, rep, "C2")
    if not rows:                                       # unreadable, or no valid data rows (already reported)
        return rep
    try:
        manifest = cm.load_json(rel_dir / "run_manifest.json")
    except (OSError, ValueError) as ex:
        rep.error("C2.manifest_match", f"cannot read run_manifest.json: {ex}")
        return rep
    if not isinstance(manifest, dict):
        rep.error("C2.manifest_match", "run_manifest.json must be a JSON object")
        return rep
    cfg = cm.load_json(Path(config_root) / "configs" / "reliability" / "allowed_values.json")
    sources, pending = set(cfg.get("reliability_train_sources", [])), set(cfg.get("pending_ta_sources", []))

    for ln, r in rows:
        for c in COLS:
            if c != "score" and not r[c]:
                rep.error("C2.required_field", f"row {ln}: {c} is empty")
        score = cm.parse_float(r["score"])
        if r["score"] == "":
            rep.error("C2.score", f"row {ln}: score is empty")
        elif score is None or not 0.0 <= score <= 1.0:
            rep.error("C2.score", f"row {ln}: score '{r['score']}' is not a number in 0-1")
        if r["method"] not in METHODS:
            rep.error("C2.method", f"row {ln}: method '{r['method']}' must be baseline, lr or mlp")
        if not CONFIG_ID_RE.match(r["method_config_id"]) or not r["method_config_id"].startswith(r["method"] + "-"):
            rep.error("C2.method_config_id", f"row {ln}: method_config_id '{r['method_config_id']}' must be <method>-<description>-v<N>")
        if r["reliability_train_source"] not in sources:
            rep.error("C2.train_source_allowed", f"row {ln}: reliability_train_source '{r['reliability_train_source']}' is not in the reliability config")
        diag = cm.parse_bool(r["diagnostic"])
        if diag is None:
            rep.error("C2.value_format", f"row {ln}: diagnostic must be true or false")
        if r["split"] not in cm.SPLITS:
            rep.error("C2.split_allowed", f"row {ln}: split '{r['split']}' is not allowed")
        elif diag is not None and diag != (not r["split"].startswith("team")):
            rep.error("C2.diagnostic_flag", f"row {ln}: split {r['split']} requires diagnostic={'false' if r['split'].startswith('team') else 'true'}")
        if r["method"] == "baseline" and r["reliability_train_source"] != "none":
            rep.error("C2.baseline_source", f"row {ln}: baseline rows need reliability_train_source=none")
        if r["method"] in ("lr", "mlp") and r["reliability_train_source"] == "none":
            rep.error("C2.trained_source_not_none", f"row {ln}: {r['method']} rows cannot use reliability_train_source=none")
        if r["reliability_train_source"] in pending:
            rep.warn("C2.pending_ta_source", f"row {ln}: source {r['reliability_train_source']}: {PENDING_TEXT}")

    rel_ids = {r["reliability_run_id"] for _, r in rows}
    if len(rel_ids) > 1:
        rep.error("C2.manifest_match", f"{len(rel_ids)} different reliability_run_id values in one file")
    elif not isinstance(manifest.get("run_id"), str) or manifest["run_id"] not in rel_ids             or manifest.get("stage") != "reliability":
        rep.error("C2.manifest_match", f"reliability_run_id {sorted(rel_ids)} / stage do not match the run manifest")

    seen = {}
    for ln, r in rows:
        key = (r["reliability_run_id"], r["image_id"], r["method"], r["method_config_id"])
        if key in seen:
            rep.error("C2.key_unique", f"row {ln}: duplicate row key {key}; first at row {seen[key]}")
        else:
            seen[key] = ln

    inf_ids = sorted({r["inference_run_id"] for _, r in rows})
    if len(inf_ids) > 1:
        rep.error("C2.single_scored_run", f"{len(inf_ids)} inference_run_id values in one file: {inf_ids}; "
                                          f"cross-contract checks not evaluated")
        return rep
    inf_id = inf_ids[0]
    if inf_id != manifest.get("scored_inference_run_id"):
        rep.error("C2.manifest_scored_run", f"inference_run_id {inf_id} != manifest scored_inference_run_id "
                                            f"{manifest.get('scored_inference_run_id')}; cross-contract checks not evaluated")
        return rep
    if cm.run_id_problem(inf_id, "inference"):
        rep.error("C2.join_c1", cm.run_id_problem(inf_id, "inference"))
        return rep
    c1_rep = cm.Report()
    c1_rows = cm.read_csv(Path(data_root) / "outputs" / "inference" / inf_id / "predictions.csv", C1_COLS, c1_rep, "C2.c1")
    if c1_rows is None:
        for c, m in c1_rep.errors:
            rep.error("C2.join_c1", f"contract-1 file for {inf_id}: {m}")
        return rep
    c1 = {r["image_id"]: r for _, r in c1_rows}

    for ln, r in rows:
        ref = c1.get(r["image_id"])
        if ref is None:
            rep.error("C2.join_c1", f"row {ln}: ({inf_id}, {r['image_id']}) is absent from contract 1")
            continue
        if r["classifier_run_id"] != ref["classifier_run_id"]:
            rep.error("C2.classifier_run_id_c1", f"row {ln}: classifier_run_id {r['classifier_run_id']} != contract 1 {ref['classifier_run_id']}")
        if r["split"] != ref["split"]:
            rep.error("C2.split_c1", f"row {ln}: split {r['split']} != contract 1 {ref['split']}")
        score, top1 = cm.parse_float(r["score"]), cm.parse_float(ref["top1_prob"])
        if r["method"] == "baseline" and score is not None and score != top1:
            rep.error("C2.baseline_identity", f"row {ln}: baseline score {r['score']} != top1_prob {ref['top1_prob']}")

    pairs = sorted({(r["method"], r["method_config_id"]) for _, r in rows})
    have = {(r["image_id"], r["method"], r["method_config_id"]) for _, r in rows}
    team_images = sorted(i for i, r in c1.items() if r["split"] in cm.TEAM_SPLITS)
    for method, cfg_id in pairs:
        missing = [i for i in team_images if (i, method, cfg_id) not in have]
        if missing:
            rep.error("C2.coverage", f"({method}, {cfg_id}) has no score for team image(s) {missing}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rel_run_dir")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"))
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT))
    a = ap.parse_args(argv)
    if not a.data_root:
        print("ERROR [C2.data_root] --data-root not given and VG_DATA_ROOT is not set\nRESULT: FAIL (1 errors, 0 warnings)")
        return 1
    return validate(a.rel_run_dir, a.data_root, a.config_root).finish()


if __name__ == "__main__":
    sys.exit(main())
