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
import io
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foundation import common as cm                    # noqa: E402
from foundation.images import check_image_bytes        # noqa: E402
from collection.strata import CODE_RE, strata_problems  # noqa: E402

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


def _check_row(ln, r, spec, conditions, unf_codes, known_codes, lists, config_root, rep):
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
    code = m.group(2) if m else None
    if r["kind"] == "K":
        if _required(r, "gsd_class", ln, rep) and lid and lists.get(lid) is not None and r["gsd_class"] not in lists[lid]:
            rep.error("M.gsd_class", f"row {ln}: gsd_class '{r['gsd_class']}' is not in category list {lid}")
        if code and code not in known_codes:
            rep.error("M.item_code", f"row {ln}: item code {code} is not in known_item_codes")
        elif code and r["gsd_class"] and r["gsd_class"] != known_codes[code]:
            rep.error("M.item_code", f"row {ln}: item {item} has code {code} ({known_codes[code]}) but gsd_class "
                                     f"'{r['gsd_class']}'")
        _must_be_blank(r, "unfamiliar_type", ln, rep, "for a known (K) item")
    elif r["kind"] == "U":
        if _required(r, "unfamiliar_type", ln, rep) and r["unfamiliar_type"] not in unf_codes:
            rep.error("M.unfamiliar_type", f"row {ln}: unfamiliar_type '{r['unfamiliar_type']}' is not a configured "
                                           f"unfamiliar code")
        if code and r["unfamiliar_type"] and r["unfamiliar_type"] != code:
            rep.error("M.item_code", f"row {ln}: unfamiliar_type '{r['unfamiliar_type']}' must equal the code in "
                                     f"item_id {item} ({code})")
        _must_be_blank(r, "gsd_class", ln, rep, "for an unfamiliar (U) item")

    # capture type, condition and photo naming
    take_ok = r["take"].isdigit() and int(r["take"]) >= 1
    if r["take"] and not take_ok:
        rep.error("M.take", f"row {ln}: take '{r['take']}' must be an integer of 1 or more")
    ct = r["capture_type"]
    idc = spec.get("id_card_condition", "IDC")
    expected = None
    if ct and ct not in values["capture_type"]:
        rep.error("M.capture_type", f"row {ln}: capture_type '{ct}' must be one of {values['capture_type']}")
    elif ct == "photo":
        if _required(r, "condition", ln, rep) and r["condition"] == idc:
            rep.error("M.condition", f"row {ln}: {idc} is the ID-card condition; use capture_type idcard for this row")
        elif r["condition"] and r["condition"] not in conditions:
            rep.error("M.condition", f"row {ln}: condition '{r['condition']}' is not in the condition config")
        expected = f"{item}_{r['condition']}_{r['take']}"
    elif ct == "idcard":
        if r["condition"] != idc:
            rep.error("M.condition", f"row {ln}: ID-card rows need condition {idc} (got '{r['condition']}')")
        expected = f"{item}_{idc}_{r['take']}"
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
        if ct == "photo":
            _required(r, "label_source", ln, rep)
            if not r["verifier"]:
                rep.pending("M.label_unverified", f"row {ln}: {r['photo_id']} has no verifier yet")
            elif not r["label_verified"]:
                rep.pending("M.label_unverified", f"row {ln}: {r['photo_id']} label_verified is blank, not yes")
    elif r["sha256"] and not cm.SHA256_RE.match(r["sha256"]):
        rep.error("M.sha256_format", f"row {ln}: sha256 must be 64 lowercase hex")
    if r["label_verified"] and r["label_verified"] not in values["label_verified"]:
        rep.error("M.label_verified", f"row {ln}: label_verified '{r['label_verified']}' must be blank or "
                                      f"{' or '.join(values['label_verified'])}; resolve the disagreement and log it")
    elif r["label_verified"] == "yes" and not r["verifier"]:
        rep.error("M.label_verified", f"row {ln}: label_verified is yes but verifier is blank")
    if r["collector"] and r["verifier"] and cm.same_person(r["collector"], r["verifier"]):
        rep.error("M.verifier_differs", f"row {ln}: verifier '{r['verifier']}' is the collector '{r['collector']}'")
    for who in ("collector", "verifier"):
        if r[who] and not re.fullmatch(r"[A-Za-z][A-Za-z .]{0,7}", r[who]):
            rep.error("M.initials_only", f"row {ln}: {who} '{r[who]}' must be initials only")
    if r["captured_date"] and not cm.valid_date(r["captured_date"]):
        rep.error("M.captured_date", f"row {ln}: captured_date '{r['captured_date']}' is not a real YYYY-MM-DD date")
    return item if m else None


def _gps_without_decoding(b):
    """GPS status of a file that does not fully decode: 'gps', 'clean' or 'unknown'.

    JPEG metadata (EXIF APP1, XMP) sits before the pixel data, so Pillow can read it from a truncated file
    without decoding pixels. Anything Pillow cannot open as a JPEG header (HEIC, other formats, garbage) is
    'unknown': its location cannot be ruled out."""
    from PIL import Image
    if any(m in b for m in (b"GPSLatitude", b"GPSLongitude")):
        return "gps"
    try:
        with Image.open(io.BytesIO(b)) as im:
            if im.format != "JPEG":
                return "unknown"
            gps = im.getexif().get_ifd(0x8825)
            return "gps" if (2 in gps or 4 in gps) else "clean"
    except Exception:
        return "unknown"


def _check_file(ln, r, data_root, images_dir, spec, seen_files, rep):
    """Check one photo file. Usable photos must be perfect. A rejected take (usable=no) is skipped, not fatal:
    a missing file is fine and decode, sha256 or duplicate problems are warnings. GPS fails for any present
    file, usable or not, because every file sits in shared storage. A file that does not decode is still
    checked for GPS from its metadata; if that is impossible (e.g. HEIC), it fails: location cannot be ruled out."""
    usable = r["usable"] == "yes"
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
        if usable:
            rep.error("M.file_missing", f"row {ln}: {rel} does not exist under the data root")
        return
    b = fp.read_bytes()
    digest = hashlib.sha256(b).hexdigest()
    if cm.SHA256_RE.match(r["sha256"]) and digest != r["sha256"]:
        if usable:
            rep.error("M.sha256_file", f"row {ln}: sha256 does not match {rel}")
        else:
            rep.warn("M.rejected_take_file", f"row {ln}: rejected take {rel}: sha256 does not match")
    usable_seen, rejected_seen = seen_files.setdefault("usable", {}), seen_files.setdefault("rejected", {})
    if usable and digest in usable_seen:
        rep.error("M.duplicate_file", f"row {ln}: same file content as usable photo at row {usable_seen[digest]}")
    elif usable and digest in rejected_seen:
        rep.warn("M.rejected_take_file", f"row {ln}: same file content as rejected take at row {rejected_seen[digest]}")
    elif not usable and (digest in usable_seen or digest in rejected_seen):
        other = usable_seen.get(digest) or rejected_seen.get(digest)
        rep.warn("M.rejected_take_file", f"row {ln}: rejected take {rel} has the same content as row {other}")
    (usable_seen if usable else rejected_seen).setdefault(digest, ln)
    errs, warns = check_image_bytes(b)
    gps_checked = any(e.startswith("GPS") or "location cannot be ruled out" in e for e in errs)
    if errs and not gps_checked:                     # the file did not decode, so GPS was never inspected
        status = _gps_without_decoding(b)
        if status == "gps":
            errs.append("GPS coordinates in metadata (file does not fully decode)")
        elif status == "unknown":
            errs.append("not a readable JPEG, so location cannot be ruled out; delete it or replace it with a "
                        "location-free JPEG copy")
    for e in errs:
        if e.startswith("GPS") or "location cannot be ruled out" in e:
            rep.error("M.no_gps", f"row {ln}: {rel}: {e}")
        elif usable:
            rep.error("M.jpeg_integrity", f"row {ln}: {rel}: {e}")
        else:
            rep.warn("M.rejected_take_file", f"row {ln}: rejected take {rel}: {e}")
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
    cfg_name = "configs/collection/allowed_values.json"
    if not isinstance(allowed, dict):
        rep.error("M.config", f"{cfg_name} must be a JSON object")
        return rep, []
    for problem in strata_problems(allowed):
        rep.error("M.unfamiliar_strata", f"{cfg_name}: {problem}")
    conditions = allowed.get("condition_codes")
    unf_codes = allowed.get("unfamiliar_codes", [])
    known_codes = allowed.get("known_item_codes")
    if not isinstance(conditions, list) or not all(isinstance(c, str) and c for c in conditions):
        rep.error("M.config", f"{cfg_name}: condition_codes must be a list of codes")
        conditions = []
    if not isinstance(known_codes, dict) or not all(isinstance(k, str) and CODE_RE.match(k) and isinstance(v, str)
                                                    and v for k, v in known_codes.items()):
        rep.error("M.config", f"{cfg_name}: known_item_codes must map 4-letter codes to GSD class names")
        known_codes = {}
    elif len(set(known_codes.values())) != len(known_codes):
        rep.error("M.config", f"{cfg_name}: known_item_codes maps two codes to the same class")
    conditions = set(conditions)
    unf_codes = set(unf_codes) if isinstance(unf_codes, list) and all(isinstance(c, str) for c in unf_codes) else set()
    lists, seen_ids, seen_files = {}, {}, {}
    item_rows = defaultdict(list)

    for ln, r in rows:
        if r["photo_id"] in seen_ids:
            rep.error("M.photo_id_unique", f"row {ln}: photo_id {r['photo_id']} also at row {seen_ids[r['photo_id']]}")
        seen_ids.setdefault(r["photo_id"], ln)
        item = _check_row(ln, r, spec, conditions, unf_codes, known_codes, lists, config_root, rep)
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
        if not any(r["capture_type"] == "idcard" for _, r in irows):
            rep.warn("M.no_id_card", f"physical item {item} has no ID-card photo")
        if not any(r["capture_type"] == "photo" and r["usable"] == "yes" for _, r in irows):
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
