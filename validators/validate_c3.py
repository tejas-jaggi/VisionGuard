"""Contract-3 validator: team_images.csv and the photo files it lists.

Usage: python validators/validate_c3.py TEAM_IMAGES_CSV [--data-root DIR] [--config-root DIR]
Photo paths are resolved against DATA_ROOT (VG_DATA_ROOT). Exit 0 = pass, 1 = fail.
Inputs are never modified."""
import argparse
import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foundation import common as cm                    # noqa: E402
from foundation.images import check_image_bytes        # noqa: E402

COLS = cm.contract_columns("c3_team_images", "team_images.csv")
REQUIRED = [c for c in COLS if c != "captured_date"]


def validate(csv_path, data_root, config_root):
    rep = cm.Report()
    rows = cm.read_csv(csv_path, COLS, rep, "C3")
    if not rows:                                       # unreadable, or no valid data rows (already reported)
        return rep
    allowed = cm.load_json(Path(config_root) / "configs" / "collection" / "allowed_values.json")
    conditions, unf_codes = set(allowed.get("condition_codes", [])), set(allowed.get("unfamiliar_codes", []))
    lists = {}

    col_ids = sorted({r["col_run_id"] for _, r in rows})
    if len(col_ids) > 1:
        rep.error("C3.col_run_id", f"{len(col_ids)} different col_run_id values in one file")
    elif cm.run_id_problem(col_ids[0], "collection_export"):
        rep.error("C3.col_run_id", cm.run_id_problem(col_ids[0], "collection_export"))

    seen_ids, seen_files = {}, {}
    splits_of = defaultdict(set)
    for ln, r in rows:
        for c in REQUIRED:
            if not r[c]:
                rep.error("C3.required_field", f"row {ln}: {c} is empty")
        pilot = r["physical_item_id"].startswith("P-") or r["image_id"].startswith("P-")
        if pilot:
            rep.error("C3.no_pilot", f"row {ln}: pilot item {r['physical_item_id']} must never appear in team_images.csv")
        elif r["physical_item_id"]:
            m = cm.ITEM_RE.match(r["physical_item_id"])
            if not m:
                rep.error("C3.item_naming", f"row {ln}: physical_item_id '{r['physical_item_id']}' must look like C-K-BANA-01")
            else:
                take = r["image_id"].rsplit("_", 1)[-1]
                if r["image_id"] != f"{r['physical_item_id']}_{r['condition']}_{take}" or not take.isdigit() or int(take) < 1:
                    rep.error("C3.item_naming", f"row {ln}: image_id '{r['image_id']}' must be <physical_item_id>_<condition>_<take>")
                if m.group(1) == "K" and r["true_label"].startswith("UNF:"):
                    rep.error("C3.item_kind_label", f"row {ln}: K item has unfamiliar label {r['true_label']}")
                if m.group(1) == "U" and not cm.UNF_RE.match(r["true_label"]):
                    rep.error("C3.item_kind_label", f"row {ln}: U item needs a UNF:<code> label")
        if r["true_label"].startswith("UNF:"):
            u = cm.UNF_RE.match(r["true_label"])
            if not u or u.group(1) not in unf_codes:
                rep.error("C3.true_label", f"row {ln}: unfamiliar label '{r['true_label']}' is not UNF:<code> with a configured code")
        if r["image_id"] in seen_ids:
            rep.error("C3.image_id_unique", f"row {ln}: image_id {r['image_id']} also at row {seen_ids[r['image_id']]}")
        seen_ids.setdefault(r["image_id"], ln)
        if r["split"] not in cm.TEAM_SPLITS:
            rep.error("C3.split_allowed", f"row {ln}: split '{r['split']}' must be team_dev or team_final")
        elif r["physical_item_id"]:
            splits_of[r["physical_item_id"]].add(r["split"])
        if r["condition"] and r["condition"] not in conditions:
            rep.error("C3.condition", f"row {ln}: condition '{r['condition']}' is not in the condition config")
        lid = r["category_list_id_at_collection"]
        if lid:
            if lid not in lists:
                lists[lid] = cm.load_category_list(config_root, lid)
            if lists[lid] is None:
                rep.error("C3.unknown_category_list", f"row {ln}: category_list_id_at_collection '{lid}' has no category file")
            elif r["label_kind_at_collection"]:
                want = "known" if r["true_label"] in lists[lid] else "unfamiliar"
                if r["label_kind_at_collection"] != want:
                    rep.error("C3.label_kind_at_collection", f"row {ln}: label_kind_at_collection '{r['label_kind_at_collection']}' "
                                                             f"should be '{want}' for list {lid}")
        if r["collector"] and r["verifier"] and cm.same_person(r["collector"], r["verifier"]):
            rep.error("C3.verifier_differs", f"row {ln}: verifier '{r['verifier']}' is the collector '{r['collector']}'")
        if r["captured_date"] and not cm.valid_date(r["captured_date"]):
            rep.error("C3.captured_date", f"row {ln}: captured_date '{r['captured_date']}' is not a real YYYY-MM-DD date")
        if r["sha256"] and not cm.SHA256_RE.match(r["sha256"]):
            rep.error("C3.sha256_format", f"row {ln}: sha256 must be 64 lowercase hex")
        if not r["relative_path"]:
            continue
        prob = cm.path_problem(r["relative_path"])
        if prob:
            rep.error("C3.relative_path", f"row {ln}: {prob}")
            continue
        try:
            fp = cm.resolve_inside(data_root, r["relative_path"])
        except ValueError as ex:
            rep.error("C3.relative_path", f"row {ln}: {ex}")
            continue
        if not fp.is_file():
            rep.error("C3.file_missing", f"row {ln}: {r['relative_path']} does not exist under the data root")
            continue
        b = fp.read_bytes()
        digest = hashlib.sha256(b).hexdigest()
        if cm.SHA256_RE.match(r["sha256"]) and digest != r["sha256"]:
            rep.error("C3.sha256_file", f"row {ln}: sha256 does not match {r['relative_path']}")
        if digest in seen_files:
            rep.error("C3.duplicate_file", f"row {ln}: same file content as row {seen_files[digest]}")
        seen_files.setdefault(digest, ln)
        errs, warns = check_image_bytes(b)
        for e in errs:
            rep.error("C3.no_gps" if e.startswith("GPS") or "location cannot be ruled out" in e else "C3.jpeg_integrity",
                      f"row {ln}: {r['relative_path']}: {e}")
        for w in warns:
            rep.warn("C3.image_metadata", f"row {ln}: {r['relative_path']}: {w}")

    for item, sp in sorted(splits_of.items()):
        if len(sp) > 1:
            rep.error("C3.item_split_separation", f"physical item {item} appears in both team_dev and team_final")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("team_images_csv")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"))
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT))
    a = ap.parse_args(argv)
    if not a.data_root:
        print("ERROR [C3.data_root] --data-root not given and VG_DATA_ROOT is not set\nRESULT: FAIL (1 errors, 0 warnings)")
        return 1
    return validate(a.team_images_csv, a.data_root, a.config_root).finish()


if __name__ == "__main__":
    sys.exit(main())
