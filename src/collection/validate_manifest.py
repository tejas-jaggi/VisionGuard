"""Full-collection manifest validator (C-... rows) and the photo files it lists.

Usage: python src/collection/validate_manifest.py MANIFEST_CSV [--data-root DIR] [--config-root DIR]
                                                    [--images-dir REL_DIR]
The column list and allowed values come from configs/collection/manifest_spec.json; condition and
unfamiliar codes from configs/collection/allowed_values.json; category lists from configs/categories/.
Photos are <images-dir>/<photo_id>.jpg under DATA_ROOT (VG_DATA_ROOT).

Exit 0 = PASS, 1 = FAIL, 2 = INCOMPLETE (no errors, but some usable item photos are not label-verified).
Inputs are never modified."""
import argparse
import hashlib
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foundation import common as cm                    # noqa: E402
from foundation.images import check_image_bytes        # noqa: E402

SPEC_PATH = "configs/collection/manifest_spec.json"
DEFAULT_IMAGES_DIR = "team_photos/images"
ITEM_LEVEL = ("kind", "gsd_class", "unfamiliar_type", "role", "category_list_id_at_collection")
PILOT_ROLES = ("dev", "test")


class ManifestReport(cm.Report):
    """A Report with a third outcome: INCOMPLETE (exit 2) when labels still await verification."""

    def __init__(self):
        super().__init__()
        self.incomplete = []

    def pending(self, check, msg):
        self.incomplete.append((check, msg))

    @property
    def status(self):
        return "FAIL" if self.errors else "INCOMPLETE" if self.incomplete else "PASS"

    def finish(self, out=None):
        out = out or sys.stdout
        for c, m in self.warnings:
            print(f"WARN [{c}] {m}", file=out)
        for c, m in self.incomplete:
            print(f"INCOMPLETE [{c}] {m}", file=out)
        for c, m in self.errors:
            print(f"ERROR [{c}] {m}", file=out)
        if self.errors:
            print(f"RESULT: FAIL ({len(self.errors)} errors, {len(self.incomplete)} incomplete, "
                  f"{len(self.warnings)} warnings)", file=out)
            return 1
        if self.incomplete:
            print(f"RESULT: INCOMPLETE ({len(self.incomplete)} incomplete, {len(self.warnings)} warnings)", file=out)
            return 2
        print("RESULT: PASS" + (f" WITH {len(self.warnings)} WARNINGS" if self.warnings else ""), file=out)
        return 0


def load_spec(config_root):
    return cm.load_json(Path(config_root) / SPEC_PATH)


def photo_relpath(images_dir, photo_id, spec):
    return f"{images_dir}/{photo_id}{spec.get('image_extension', '.jpg')}"


def _required(row, name, ln, rep):
    if not row[name]:
        rep.error("M.required_field", f"row {ln}: {name} is empty")
        return False
    return True


def _must_be_blank(row, name, ln, rep, why):
    if row[name]:
        rep.error("M.must_be_blank", f"row {ln}: {name} must be blank {why} (got '{row[name]}')")


def _check_row(ln, r, spec, conditions, unf_codes, lists, config_root, rep):
    """Row-level rules. Returns the row's item_id when it is well formed, else None."""
    values = spec["values"]
    for name in ("photo_id", "item_id", "phase", "kind", "capture_type", "take", "usable", "role", "collector",
                 "category_list_id_at_collection"):
        _required(r, name, ln, rep)

    item = r["item_id"]
    if item.startswith("P-") or r["photo_id"].startswith("P-") or r["phase"] == "P":
        rep.error("M.no_pilot", f"row {ln}: pilot row {r['photo_id'] or item} is never allowed in a collection manifest")
        return None
    m = cm.ITEM_RE.match(item)
    if item and not m:
        rep.error("M.item_naming", f"row {ln}: item_id '{item}' must look like C-K-BANA-01")
    if r["phase"] and r["phase"] not in values["phase"]:
        rep.error("M.phase", f"row {ln}: phase '{r['phase']}' must be one of {values['phase']}")
    if r["kind"] and r["kind"] not in values["kind"]:
        rep.error("M.kind", f"row {ln}: kind '{r['kind']}' must be one of {values['kind']}")
    elif m and r["kind"] and r["kind"] != m.group(1):
        rep.error("M.kind", f"row {ln}: kind '{r['kind']}' does not match item_id {item}")

    # label: a known item names a class from its collection-time list; an unfamiliar item names a configured code
    lid = r["category_list_id_at_collection"]
    if lid and lid not in lists:
        lists[lid] = cm.load_category_list(config_root, lid)
    if lid and lists[lid] is None:
        rep.error("M.unknown_category_list", f"row {ln}: category_list_id_at_collection '{lid}' has no category file")
    if r["kind"] == "K":
        if _required(r, "gsd_class", ln, rep) and lid and lists.get(lid) is not None and r["gsd_class"] not in lists[lid]:
            rep.error("M.gsd_class", f"row {ln}: gsd_class '{r['gsd_class']}' is not in category list {lid}")
        _must_be_blank(r, "unfamiliar_type", ln, rep, "for a known (K) item")
    elif r["kind"] == "U":
        if _required(r, "unfamiliar_type", ln, rep) and r["unfamiliar_type"] not in unf_codes:
            rep.error("M.unfamiliar_type", f"row {ln}: unfamiliar_type '{r['unfamiliar_type']}' is not a configured "
                                           f"unfamiliar code")
        _must_be_blank(r, "gsd_class", ln, rep, "for an unfamiliar (U) item")

    # capture type, condition and photo naming
    take_ok = r["take"].isdigit() and int(r["take"]) >= 1
    if r["take"] and not take_ok:
        rep.error("M.take", f"row {ln}: take '{r['take']}' must be an integer of 1 or more")
    ct = r["capture_type"]
    if ct and ct not in values["capture_type"]:
        rep.error("M.capture_type", f"row {ln}: capture_type '{ct}' must be one of {values['capture_type']}")
    elif ct == "item":
        if _required(r, "condition", ln, rep) and r["condition"] not in conditions:
            rep.error("M.condition", f"row {ln}: condition '{r['condition']}' is not in the condition config")
        expected = f"{item}_{r['condition']}_{r['take']}"
    elif ct == "id_card":
        _must_be_blank(r, "condition", ln, rep, "for an ID-card photo")
        expected = f"{item}_{spec['id_card_tag']}_{r['take']}"
    else:
        expected = None
    if expected and m and take_ok and r["photo_id"] and r["photo_id"] != expected:
        rep.error("M.photo_naming", f"row {ln}: photo_id '{r['photo_id']}' should be '{expected}'")

    # usability, role, people and dates
    if r["usable"] and r["usable"] not in values["usable"]:
        rep.error("M.usable", f"row {ln}: usable '{r['usable']}' must be one of {values['usable']}")
    if r["usable"] == "no":
        _required(r, "reject_reason", ln, rep)
    if r["role"] in PILOT_ROLES:
        rep.error("M.role", f"row {ln}: role '{r['role']}' is a pilot-only value; use team_dev or team_final")
    elif r["role"] and r["role"] not in values["role"]:
        rep.error("M.role", f"row {ln}: role '{r['role']}' must be one of {values['role']}")
    elif r["kind"] == "U" and r["role"] in spec.get("known_only_roles", []):
        rep.error("M.unfamiliar_in_dev", f"row {ln}: unfamiliar item {item} cannot be in {r['role']} "
                                         f"(development photos are known items only)")
    if r["usable"] == "yes":
        if _required(r, "sha256", ln, rep) and not cm.SHA256_RE.match(r["sha256"]):
            rep.error("M.sha256_format", f"row {ln}: sha256 must be 64 lowercase hex")
        if ct == "item":
            _required(r, "label_source", ln, rep)
            if not r["verifier"]:
                rep.pending("M.label_unverified", f"row {ln}: {r['photo_id']} has no verifier yet")
            elif r["label_verified"] != "yes":
                rep.pending("M.label_unverified", f"row {ln}: {r['photo_id']} label_verified is "
                                                  f"'{r['label_verified'] or 'blank'}', not yes")
    elif r["sha256"] and not cm.SHA256_RE.match(r["sha256"]):
        rep.error("M.sha256_format", f"row {ln}: sha256 must be 64 lowercase hex")
    if r["label_verified"] and r["label_verified"] not in values["label_verified"]:
        rep.error("M.label_verified", f"row {ln}: label_verified '{r['label_verified']}' must be one of "
                                      f"{values['label_verified']}")
    if r["collector"] and r["verifier"] and cm.same_person(r["collector"], r["verifier"]):
        rep.error("M.verifier_differs", f"row {ln}: verifier '{r['verifier']}' is the collector '{r['collector']}'")
    for who in ("collector", "verifier"):
        if r[who] and not re.fullmatch(r"[A-Za-z][A-Za-z .]{0,7}", r[who]):
            rep.error("M.initials_only", f"row {ln}: {who} '{r[who]}' must be initials only")
    if r["captured_date"] and not cm.valid_date(r["captured_date"]):
        rep.error("M.captured_date", f"row {ln}: captured_date '{r['captured_date']}' is not a real YYYY-MM-DD date")
    return item if m else None


def _check_file(ln, r, data_root, images_dir, spec, seen_files, rep):
    rel = photo_relpath(images_dir, r["photo_id"], spec)
    prob = cm.path_problem(rel)
    if prob:
        rep.error("M.photo_path", f"row {ln}: {prob}")
        return
    try:
        fp = cm.resolve_inside(data_root, rel)
    except ValueError as ex:
        rep.error("M.photo_path", f"row {ln}: {ex}")
        return
    if not fp.is_file():
        if r["usable"] == "yes":
            rep.error("M.file_missing", f"row {ln}: {rel} does not exist under the data root")
        return
    b = fp.read_bytes()
    digest = hashlib.sha256(b).hexdigest()
    if cm.SHA256_RE.match(r["sha256"]) and digest != r["sha256"]:
        rep.error("M.sha256_file", f"row {ln}: sha256 does not match {rel}")
    if digest in seen_files:
        rep.error("M.duplicate_file", f"row {ln}: same file content as row {seen_files[digest]}")
    seen_files.setdefault(digest, ln)
    errs, warns = check_image_bytes(b)
    for e in errs:
        rep.error("M.no_gps" if e.startswith("GPS") or "location cannot be ruled out" in e else "M.jpeg_integrity",
                  f"row {ln}: {rel}: {e}")
    for w in warns:
        rep.warn("M.image_metadata", f"row {ln}: {rel}: {w}")


def validate(manifest_path, data_root, config_root=cm.REPO_ROOT, images_dir=DEFAULT_IMAGES_DIR):
    """Validate a collection manifest. Returns (ManifestReport, rows), rows = [(line_no, row_dict)]."""
    rep = ManifestReport()
    try:
        spec = load_spec(config_root)
        allowed = cm.load_json(Path(config_root) / "configs" / "collection" / "allowed_values.json")
    except (OSError, ValueError) as ex:
        rep.error("M.config", f"cannot read collection config: {ex}")
        return rep, []
    prob = cm.path_problem(images_dir)
    if prob:
        rep.error("M.images_dir", f"images_dir: {prob}")
        return rep, []
    cols = [c["name"] for c in spec["columns"]]
    rows = cm.read_csv(manifest_path, cols, rep, "M")
    if not rows:
        return rep, []
    conditions, unf_codes = set(allowed.get("condition_codes", [])), set(allowed.get("unfamiliar_codes", []))
    lists, seen_ids, seen_files = {}, {}, {}
    item_rows = defaultdict(list)

    for ln, r in rows:
        if r["photo_id"] in seen_ids:
            rep.error("M.photo_id_unique", f"row {ln}: photo_id {r['photo_id']} also at row {seen_ids[r['photo_id']]}")
        seen_ids.setdefault(r["photo_id"], ln)
        item = _check_row(ln, r, spec, conditions, unf_codes, lists, config_root, rep)
        if item:
            item_rows[item].append((ln, r))
        if r["photo_id"] and not r["photo_id"].startswith("P-"):
            _check_file(ln, r, data_root, images_dir, spec, seen_files, rep)

    for item, irows in sorted(item_rows.items()):
        for field in ITEM_LEVEL:
            vals = sorted({r[field] for _, r in irows})
            if len(vals) > 1:
                check = "M.item_split_separation" if field == "role" else "M.item_consistency"
                what = "appears in both team_dev and team_final" if field == "role" else f"has several {field} values {vals}"
                rep.error(check, f"physical item {item} {what}")
        if not any(r["capture_type"] == "id_card" for _, r in irows):
            rep.warn("M.no_id_card", f"physical item {item} has no ID-card photo")
        if not any(r["capture_type"] == "item" and r["usable"] == "yes" for _, r in irows):
            rep.warn("M.no_usable_photo", f"physical item {item} has no usable item photo")
    return rep, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest_csv")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"))
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT))
    ap.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR, help="photo folder relative to the data root")
    a = ap.parse_args(argv)
    if not a.data_root:
        print("ERROR [M.data_root] --data-root not given and VG_DATA_ROOT is not set\nRESULT: FAIL (1 errors, 0 warnings)")
        return 1
    rep, _ = validate(a.manifest_csv, a.data_root, a.config_root, a.images_dir)
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
