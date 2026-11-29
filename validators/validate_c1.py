"""Contract-1 validator: predictions.csv + arrays.npz + the inference run manifest.

Usage: python validators/validate_c1.py RUN_DIR [--config-root DIR]
RUN_DIR holds predictions.csv, arrays.npz and run_manifest.json. --config-root (default: this
repository) holds configs/categories, configs/collection and configs/approvals.
Exit 0 = pass, 1 = fail. Inputs are never modified."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foundation import common as cm                    # noqa: E402

COLS = cm.contract_columns("c1_predictions", "predictions.csv")
P = "C1"


def _single(rows, field, rep, check):
    vals = sorted({r[field] for _, r in rows})
    if len(vals) > 1:
        rep.error(check, f"{len(vals)} different {field} values in one file: {vals}")
        return None
    return vals[0] if vals else None


def validate(run_dir, config_root):
    rep = cm.Report()
    run_dir, config_root = Path(run_dir), Path(config_root)
    rows = cm.read_csv(run_dir / "predictions.csv", COLS, rep, P)
    if rows is None:
        return rep
    try:
        manifest = cm.load_json(run_dir / "run_manifest.json")
    except (OSError, ValueError) as ex:
        rep.error("C1.manifest_match", f"cannot read run_manifest.json: {ex}")
        manifest = {}
    if not isinstance(manifest, dict):
        rep.error("C1.manifest_match", "run_manifest.json must be a JSON object")
        manifest = {}
    allowed = cm.load_json(config_root / "configs" / "collection" / "allowed_values.json")
    conditions, unf_codes = set(allowed.get("condition_codes", [])), set(allowed.get("unfamiliar_codes", []))

    # --- per-row field rules ---------------------------------------------------------------------
    ok_split = {}
    for ln, r in rows:
        team = r["source"] == "team"
        for c in ("inference_run_id", "classifier_run_id", "image_id", "source", "split", "category_list_id",
                  "true_label", "label_kind", "pred_label", "top1_prob", "in_classifier_training",
                  "preprocess_id", "checkpoint_sha256"):
            if not r[c]:
                rep.error("C1.required_field", f"row {ln}: {c} is empty")
        for c in ("physical_item_id", "category_list_id_at_collection", "label_kind_at_collection", "condition"):
            if team and not r[c]:
                rep.error("C1.required_field", f"row {ln}: {c} is required for team rows")
            if r["source"] == "gsd" and r[c]:
                rep.error("C1.required_field", f"row {ln}: {c} must be blank for GSD rows")
        if r["source"] not in ("gsd", "team"):
            rep.error("C1.source_split", f"row {ln}: source '{r['source']}' must be gsd or team")
        if r["split"] not in cm.SPLITS:
            rep.error("C1.split_allowed", f"row {ln}: split '{r['split']}' is not allowed")
        else:
            ok_split[ln] = True
            if r["source"] in ("gsd", "team") and r["split"].startswith("team") != team:
                rep.error("C1.source_split", f"row {ln}: source '{r['source']}' does not match split '{r['split']}'")
        for c in ("label_kind",) + (("label_kind_at_collection",) if team else ()):
            if r[c] and r[c] not in ("known", "unfamiliar"):
                rep.error("C1.label_kind", f"row {ln}: {c} '{r[c]}' must be known or unfamiliar")
        if cm.parse_bool(r["in_classifier_training"]) is None:
            rep.error("C1.value_format", f"row {ln}: in_classifier_training must be true or false")
        top1 = cm.parse_float(r["top1_prob"])
        if top1 is None or not 0.0 <= top1 <= 1.0:
            rep.error("C1.value_format", f"row {ln}: top1_prob '{r['top1_prob']}' must be a number in 0-1")
        if r["fold"] and not (r["fold"].isdigit()):
            rep.error("C1.value_format", f"row {ln}: fold '{r['fold']}' must be a non-negative integer")
        if r["checkpoint_sha256"] and not cm.SHA256_RE.match(r["checkpoint_sha256"]):
            rep.error("C1.value_format", f"row {ln}: checkpoint_sha256 must be 64 lowercase hex")
        if team:
            if r["condition"] and r["condition"] not in conditions:
                rep.error("C1.condition", f"row {ln}: condition '{r['condition']}' is not in the condition config")
            m = cm.ITEM_RE.match(r["physical_item_id"])
            if not m:
                rep.error("C1.item_naming", f"row {ln}: physical_item_id '{r['physical_item_id']}' must look like C-K-BANA-01")
            else:
                if not (r["image_id"].startswith(r["physical_item_id"] + f"_{r['condition']}_")
                        and r["image_id"].rsplit("_", 1)[-1].isdigit() and int(r["image_id"].rsplit("_", 1)[-1]) >= 1):
                    rep.error("C1.item_naming", f"row {ln}: image_id '{r['image_id']}' must be <physical_item_id>_<condition>_<take>")
                unf = cm.UNF_RE.match(r["true_label"])
                if m.group(1) == "K" and r["true_label"].startswith("UNF:"):
                    rep.error("C1.item_kind_label", f"row {ln}: K item {r['physical_item_id']} has unfamiliar label {r['true_label']}")
                if m.group(1) == "U" and not unf:
                    rep.error("C1.item_kind_label", f"row {ln}: U item {r['physical_item_id']} needs a UNF:<code> label")
        if r["true_label"].startswith("UNF:"):
            unf = cm.UNF_RE.match(r["true_label"])
            if not unf or unf.group(1) not in unf_codes:
                rep.error("C1.true_label", f"row {ln}: unfamiliar label '{r['true_label']}' is not UNF:<code> with a configured code")

    # --- one run, one checkpoint, one list per file ------------------------------------------------
    inf_id = _single(rows, "inference_run_id", rep, "C1.single_inference_run_id")
    clf_id = _single(rows, "classifier_run_id", rep, "C1.single_classifier_run_id")
    ckpt = _single(rows, "checkpoint_sha256", rep, "C1.single_checkpoint_sha256")
    list_id = _single(rows, "category_list_id", rep, "C1.single_category_list_id")

    seen = {}
    for ln, r in rows:
        key = (r["inference_run_id"], r["image_id"])
        if key in seen:
            rep.error("C1.key_unique", f"row {ln}: duplicate (inference_run_id, image_id) {key}; first at row {seen[key]}")
        else:
            seen[key] = ln

    # --- manifest match and checkpoint provenance ----------------------------------------------------
    m_clf = manifest.get("classifier_run_id")
    if manifest:
        if manifest.get("stage") != "inference":
            rep.error("C1.manifest_match", f"run manifest stage is '{manifest.get('stage')}', expected inference")
        if inf_id is not None and manifest.get("run_id") != inf_id:
            rep.error("C1.manifest_match", f"inference_run_id {inf_id} != run manifest run_id {manifest.get('run_id')}")
        if clf_id is not None and m_clf != clf_id:
            rep.error("C1.manifest_match", f"classifier_run_id {clf_id} != run manifest classifier_run_id {m_clf}")
        if ckpt is not None and m_clf:
            prefix = f"outputs/classifier/{m_clf}/"
            inputs = manifest.get("inputs")
            hits = [i for i in (inputs if isinstance(inputs, list) else []) if isinstance(i, dict)
                    and i.get("sha256") == ckpt and str(i.get("path", "")).startswith(prefix)]
            if len(hits) != 1:
                rep.error("C1.checkpoint_manifest", f"run manifest must list exactly one input under {prefix} with "
                                                    f"sha256 = checkpoint_sha256 (found {len(hits)})")

    # --- leakage, label kinds, list membership ------------------------------------------------------
    names = cm.load_category_list(config_root, list_id) if list_id else None
    if list_id and names is None:
        rep.error("C1.unknown_category_list", f"category list '{list_id}' has no valid category file")
    for ln, r in rows:
        if r["split"] == "gsd_test" and r["in_classifier_training"] == "true":
            rep.error("C1.gsd_test_leakage", f"row {ln}: gsd_test image {r['image_id']} has in_classifier_training=true")
        if names is not None:
            want = "known" if r["true_label"] in names else "unfamiliar"
            if r["label_kind"] in ("known", "unfamiliar") and r["label_kind"] != want:
                rep.error("C1.label_kind", f"row {ln}: label_kind '{r['label_kind']}' should be '{want}' for list {list_id}")
            if r["pred_label"] and r["pred_label"] not in names:
                rep.error("C1.pred_in_list", f"row {ln}: pred_label '{r['pred_label']}' is not in list {list_id}")

    # --- arrays.npz ---------------------------------------------------------------------------------
    try:
        arrays = cm.load_npz(run_dir / "arrays.npz")
    except ValueError as ex:
        rep.error("C1.npz_structure", str(ex))
        arrays = None
    if arrays is not None:
        ids, logits, feats = arrays.get("image_id"), arrays.get("logits"), arrays.get("features")
        problems = []
        if ids is None or ids.dtype.kind != "U" or ids.ndim != 1:
            problems.append("image_id must be a 1-D string array")
        if logits is None or logits.dtype != "float32" or logits.ndim != 2:
            problems.append("logits must be a 2-D float32 array")
        if feats is None or feats.dtype != "float32" or feats.ndim != 2 or feats.shape[1] < 1:
            problems.append("features must be a 2-D float32 array with at least one column")
        if not problems and not (len(ids) == logits.shape[0] == feats.shape[0]):
            problems.append("image_id, logits and features must have the same number of rows")
        if not problems and len(set(ids.tolist())) != len(ids):
            problems.append("image_id values in arrays.npz are not unique")
        for msg in problems:
            rep.error("C1.npz_structure", msg)
        if not problems:
            csv_ids, npz_ids = {r["image_id"] for _, r in rows}, set(ids.tolist())
            if csv_ids != npz_ids:
                rep.error("C1.npz_ids", f"npz image_id set differs from CSV: missing from npz {sorted(csv_ids - npz_ids)[:5]}, "
                                        f"extra in npz {sorted(npz_ids - csv_ids)[:5]}")
            width_ok = names is None or logits.shape[1] == len(names)
            if not width_ok:
                rep.error("C1.logits_width", f"logits width {logits.shape[1]} != category list length {len(names)}")
            if width_ok:
                index = {v: i for i, v in enumerate(ids.tolist())}
                for ln, r in rows:
                    top1 = cm.parse_float(r["top1_prob"])
                    if r["image_id"] in index and top1 is not None:
                        want = cm.softmax_max(logits[index[r["image_id"]]])
                        if want is None:
                            rep.error("C1.top1_softmax", f"row {ln}: logits row for {r['image_id']} contains NaN or infinity")
                        elif abs(want - top1) > 1e-6:
                            rep.error("C1.top1_softmax", f"row {ln}: top1_prob {top1} != max softmax {want:.9f}")

    # --- physical-item separation ---------------------------------------------------------------------
    splits_of = defaultdict(set)
    for ln, r in rows:
        if r["split"] in cm.TEAM_SPLITS and r["physical_item_id"]:
            splits_of[r["physical_item_id"]].add(r["split"])
    for item, sp in sorted(splits_of.items()):
        if len(sp) > 1:
            rep.error("C1.item_split_separation", f"physical item {item} appears in both team_dev and team_final")

    # --- provenance gate --------------------------------------------------------------------------------
    if list_id is not None:
        _provenance(rows, list_id, names, manifest, config_root, rep)
    return rep


def _provenance(rows, list_id, names, manifest, config_root, rep):
    changed = defaultdict(set)                          # from-list -> changed image_ids
    for ln, r in rows:
        if r["source"] != "team" or not r["category_list_id_at_collection"]:
            continue
        if r["category_list_id_at_collection"] == list_id:
            if r["label_kind"] != r["label_kind_at_collection"]:
                rep.error("C1.provenance_same_list", f"row {ln}: same list {list_id} but label_kind '{r['label_kind']}' "
                                                     f"!= label_kind_at_collection '{r['label_kind_at_collection']}'")
        elif r["label_kind"] != r["label_kind_at_collection"]:
            changed[r["category_list_id_at_collection"]].add(r["image_id"])

    records, seen_from = {}, set()
    entries = manifest.get("label_kind_approvals") or []
    if not isinstance(entries, list):
        rep.error("C1.approval_record", "run manifest label_kind_approvals must be a list of {path, sha256} entries")
        entries = []
    suffix = f"_to_{list_id}.csv"
    for ent in entries:
        path = ent.get("path") if isinstance(ent, dict) else None
        prob = cm.path_problem(path) if path is not None else "missing path"
        if prob:
            rep.error("C1.approval_record", f"approval record path: {prob}")
            continue
        try:
            fp = cm.resolve_inside(config_root, path)
        except ValueError as ex:
            rep.error("C1.approval_record", str(ex))
            continue
        name = fp.name
        if not (name.startswith("label_kind_changes_") and name.endswith(suffix)) or len(name) <= len("label_kind_changes_") + len(suffix):
            rep.error("C1.approval_mismatch", f"approval record {name} is not label_kind_changes_<from>{suffix}")
            continue
        frm = name[len("label_kind_changes_"):-len(suffix)]
        if not fp.is_file():
            rep.error("C1.approval_record", f"approval record {path} does not exist")
            continue
        if cm.sha256_file(fp) != ent.get("sha256"):
            rep.error("C1.approval_record", f"approval record {path} sha256 does not match the run manifest")
            continue
        sub = cm.Report()
        rec_rows = cm.read_csv(fp, ["image_id", "approved_by", "approved_date"], sub, "C1.approval_record")
        for c, m in sub.errors:
            rep.error(c, f"{name}: {m}")
        if rec_rows is None:
            continue
        ids = [r["image_id"] for _, r in rec_rows]
        for ln, r in rec_rows:
            if not r["approved_by"].strip() or not cm.valid_date(r["approved_date"]):
                rep.error("C1.approval_record", f"{name} row {ln}: approved_by must be initials and approved_date a real YYYY-MM-DD date")
        if len(set(ids)) != len(ids):
            rep.error("C1.approval_mismatch", f"{name} lists an image_id more than once")
        if frm in seen_from:
            rep.error("C1.approval_mismatch", f"more than one approval record for collection list {frm}")
        seen_from.add(frm)
        records[frm] = set(ids)

    if changed and not records:
        for frm, ids in sorted(changed.items()):
            rep.error("C1.provenance_review_gate", f"{len(ids)} row(s) collected under {frm} change label_kind under {list_id} "
                                                   f"and no approval record was supplied")
        return
    for frm, ids in sorted(changed.items()):
        if frm not in records:
            rep.error("C1.approval_coverage", f"no approval record covers the {len(ids)} changed row(s) collected under {frm}")
    for frm, ids in sorted(records.items()):
        want = changed.get(frm, set())
        if ids != want:
            rep.error("C1.approval_mismatch", f"record {frm}->{list_id} must list exactly the changed rows: "
                                              f"missing {sorted(want - ids)}, extra {sorted(ids - want)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT))
    a = ap.parse_args(argv)
    return validate(a.run_dir, a.config_root).finish()


if __name__ == "__main__":
    sys.exit(main())
