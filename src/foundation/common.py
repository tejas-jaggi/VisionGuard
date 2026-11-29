"""Shared helpers for the contract validators, the fixture generator and the run-manifest helper."""
import csv
import datetime as _dt
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "contracts"

STAGE_CODES = {"classifier": "clf", "inference": "inf", "reliability": "rel",
               "evaluation": "eval", "collection_export": "col"}
RUN_ID_RE = re.compile(r"^(clf|inf|rel|eval|col)-(\d{8})-(\d{6})-([0-9a-f]{4})$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
LIST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SPLITS = ("gsd_train", "gsd_val", "gsd_test", "team_dev", "team_final")
TEAM_SPLITS = ("team_dev", "team_final")
ITEM_RE = re.compile(r"^C-(K|U)-([A-Z]{4})-(\d{2})$")
UNF_RE = re.compile(r"^UNF:([A-Z0-9]+)$")


# --- reporting -----------------------------------------------------------------------------------
class Report:
    """Collects errors and warnings as (check_id, message) pairs and prints the final result."""

    def __init__(self):
        self.errors, self.warnings = [], []

    def error(self, check, msg):
        self.errors.append((check, msg))

    def warn(self, check, msg):
        self.warnings.append((check, msg))

    def has(self, check):
        return any(c == check for c, _ in self.errors)

    def finish(self, out=None):
        import sys
        out = out or sys.stdout
        for c, m in self.warnings:
            print(f"WARN [{c}] {m}", file=out)
        for c, m in self.errors:
            print(f"ERROR [{c}] {m}", file=out)
        if self.errors:
            print(f"RESULT: FAIL ({len(self.errors)} errors, {len(self.warnings)} warnings)", file=out)
            return 1
        print("RESULT: PASS" + (f" WITH {len(self.warnings)} WARNINGS" if self.warnings else ""), file=out)
        return 0


# --- identifiers and paths -----------------------------------------------------------------------
def run_id_problem(run_id, stage=None):
    """Return a problem description, or None when run_id is well formed (and matches stage)."""
    if not isinstance(run_id, str):
        return f"run_id must be a string, got {type(run_id).__name__}"
    m = RUN_ID_RE.match(run_id)
    if not m:
        return f"run_id '{run_id}' does not match <code>-<YYYYMMDD>-<HHMMSS>-<4 hex>"
    try:
        _dt.datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S")
    except ValueError:
        return f"run_id '{run_id}' has an impossible date or time"
    if stage is not None and STAGE_CODES.get(stage) != m.group(1):
        return f"run_id code '{m.group(1)}' does not match stage '{stage}'"
    return None


def path_problem(p):
    """Return a problem description, or None when p is a safe relative POSIX path."""
    if not isinstance(p, str):
        return f"path must be a string, got {type(p).__name__}"
    if p == "":
        return "path is empty"
    if "\\" in p:
        return f"path '{p}' contains a backslash"
    if p.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", p):
        return f"path '{p}' is absolute"
    parts = p.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return f"path '{p}' has an empty, '.' or '..' component"
    return None


def resolve_inside(root, rel):
    """Resolve rel under root and refuse anything that escapes root (including through symlinks)."""
    root = Path(root).resolve()
    target = (root / rel).resolve()
    if target != root and not target.is_relative_to(root):
        raise ValueError(f"path '{rel}' resolves outside {root}")
    return target


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- values ----------------------------------------------------------------------------------------
def parse_bool(s):
    return {"true": True, "false": False}.get(s)


def parse_float(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def valid_date(s):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s or ""):
        return False
    try:
        _dt.date.fromisoformat(s)
        return True
    except ValueError:
        return False


def same_person(a, b):
    """Initials compared ignoring case, spaces and dots ('T.J.' == 'tj'), as in the pilot kit."""
    norm = lambda s: re.sub(r"[\s.]", "", s).casefold()
    return norm(a) == norm(b)


# --- contracts and configuration ---------------------------------------------------------------------
def load_contract(name):
    return json.loads((CONTRACTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def contract_columns(name, filename):
    return [c["name"] for c in load_contract(name)["files"][filename]["columns"]]


def load_json(path):
    """Parse a JSON file. Raises OSError or ValueError (including for JSON nested too deeply to parse)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except RecursionError:
        raise ValueError(f"{Path(path).name} is nested too deeply to parse") from None


def load_category_list(config_root, list_id):
    """Return the ordered class names of a category list, or None if it does not exist or is invalid."""
    if not list_id or not LIST_ID_RE.match(list_id) or ".." in list_id:
        return None
    p = Path(config_root) / "configs" / "categories" / f"{list_id}.csv"
    if not p.is_file():
        return None
    rep = Report()
    rows = read_csv(p, ["class_name", "gsd_class_id"], rep, "category_list")
    if rows is None or rep.errors:
        return None
    names = [r["class_name"] for _, r in rows]
    return names if len(set(names)) == len(names) and all(names) else None


# --- strict CSV --------------------------------------------------------------------------------------
def read_csv(path, columns, report, prefix):
    """Read a UTF-8 CSV whose header must equal `columns` exactly. Returns [(line_no, row)] or None.

    Malformed rows (extra or missing cells) are reported by line number and left out of the result."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        report.error(f"{prefix}.encoding", f"{Path(path).name} is not UTF-8 text")
        return None
    except OSError as ex:
        report.error(f"{prefix}.missing_file", f"cannot read {Path(path).name}: {ex}")
        return None
    rd = csv.DictReader(io.StringIO(text, newline=""))
    if rd.fieldnames != columns:
        report.error(f"{prefix}.header", f"{Path(path).name} columns must be exactly: {','.join(columns)} "
                                         f"(got {','.join(rd.fieldnames or [])})")
        return None
    rows = []
    for r in rd:
        ln = rd.line_num
        if None in r:
            report.error(f"{prefix}.malformed_row", f"row {ln}: {len(r[None])} extra cell(s)")
        elif any(v is None for v in r.values()):
            report.error(f"{prefix}.malformed_row", f"row {ln}: missing cell(s)")
        else:
            rows.append((ln, r))
    if not rows and not report.errors:
        report.error(f"{prefix}.no_rows", f"{Path(path).name} has no data rows")
    return rows


def write_csv(path, columns, rows):
    """Write rows (dicts) with LF line endings and UTF-8, no BOM."""
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    Path(path).write_bytes(buf.getvalue().encode("utf-8"))


def write_json(path, obj, exclusive=False):
    """Write JSON (UTF-8, LF). With exclusive=True an existing file is never replaced (FileExistsError)."""
    with open(path, "xb" if exclusive else "wb") as fh:
        fh.write((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


# --- npz ---------------------------------------------------------------------------------------------
def save_npz(path, **arrays):
    """Write an .npz with fixed member timestamps, so identical arrays give identical bytes."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arrays[name]), allow_pickle=False)
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            z.writestr(zi, buf.getvalue())


def load_npz(path):
    """Load all arrays from an .npz without pickle; raise ValueError for object arrays or bad files."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    except (ValueError, OSError, zipfile.BadZipFile) as ex:
        raise ValueError(f"cannot load {Path(path).name} without pickle: {ex}") from ex


def softmax_max(logits_row):
    """Largest softmax probability of one logits row, or None if the row contains NaN or infinity."""
    x = np.asarray(logits_row, dtype=np.float64)
    if not np.isfinite(x).all():
        return None
    e = np.exp(x - x.max())
    return float((e / e.sum()).max())
