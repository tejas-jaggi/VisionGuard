"""A1: read-only GroceryStoreDataset (GSD) loader.

Reads the dataset **in place**, either from the original ZIP or from an extracted copy, and never
writes to it. A dataset path inside this repository is refused: the dataset must live outside Git.

The dataset folder (``dataset/`` in the ZIP) holds:
- ``classes.csv``: the 81 fine classes. Columns: class name, class ID, coarse class name, coarse class ID,
  iconic-image path, description path.
- ``train.txt``, ``val.txt``, ``test.txt``: one line per image, ``<path>, <class id>, <coarse id>``. The path
  is relative to the dataset folder and starts with the split folder, e.g.
  ``train/Fruit/Apple/Golden-Delicious/Golden-Delicious_001.jpg``. That path is the contract ``image_id`` (FZ-4).

Every malformed or unexpected line is reported with its line number (``GSDError.problems``); no entry is
skipped silently. The GSD split boundaries are kept exactly: an image belongs to the split whose index file
lists it, under the split names of FZ-6 (``gsd_train``, ``gsd_val``, ``gsd_test``).

Command line (read-only inventory; prints counts and never opens an image):
    python src/classifier/gsd.py --gsd <GroceryStoreDataset ZIP or folder> --category-list K37-draft \\
        [--expect-in-list gsd_train=1328,gsd_val=158,gsd_test=1291] [--json] [--no-file-check]
Exit 0 = pass, 1 = fail (malformed dataset or list, or a count that differs from --expect-in-list)."""
import argparse
import csv
import hashlib
import io
import json
import lzma
import os
import re
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):                           # run as a script: make src/ importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foundation import common as cm                    # noqa: E402

SPLIT_FILES = {"gsd_train": "train.txt", "gsd_val": "val.txt", "gsd_test": "test.txt"}
CLASSES_FILE = "classes.csv"
CLASSES_HEADER = ["Class Name (str)", "Class ID (int)", "Coarse Class Name (str)", "Coarse Class ID (int)",
                  "Iconic Image Path (str)", "Product Description Path (str)"]
CATEGORY_COLUMNS = [c["name"] for c in cm.load_contract("category_list")["columns"]]
NEVER_TRAIN = ("gsd_test",)                             # v0.6 A: the classifier never trains on GSD test
MAX_PRINTED_PROBLEMS = 50
_INT = re.compile(r"^[0-9]+$")
_ZIP_DATASET_INDEX = re.compile(r"^([^/]+/)?dataset/train\.txt$")


class GSDError(ValueError):
    """The dataset, an index file or a category list is missing or malformed. `problems` lists each issue."""

    def __init__(self, message, problems=()):
        self.message, self.problems = message, list(problems)
        super().__init__("\n  ".join([message, *self.problems]))


@dataclass(frozen=True)
class GSDClass:
    class_id: int
    name: str
    coarse_id: int
    coarse_name: str


@dataclass(frozen=True)
class GSDImage:
    image_id: str                                       # index path, e.g. train/Fruit/Banana/Banana_001.jpg
    split: str                                          # gsd_train, gsd_val or gsd_test
    class_id: int
    coarse_id: int
    class_name: str


@dataclass(frozen=True)
class CategoryList:
    list_id: str
    names: tuple                                        # row order = logits column order (FZ-11)
    gsd_ids: tuple
    sha256: str = ""                                    # hash of the exact file bytes the names were parsed from


def _int(s):
    return int(s) if _INT.match(s or "") else None


class GSDSource:
    """A read-only view of the dataset folder inside a ZIP or an extracted copy. Use as a context manager."""

    def __init__(self, path, *, repo_root=cm.REPO_ROOT):
        p = Path(path)
        if not p.exists():
            raise GSDError(f"dataset path {p} does not exist")
        resolved, repo = p.resolve(), Path(repo_root).resolve()
        if resolved == repo or resolved.is_relative_to(repo):
            raise GSDError(f"dataset path {p} is inside the repository; keep GroceryStoreDataset outside it")
        self.path, self._zip, self._listings = p, None, {}
        if p.is_dir():
            self.kind, self._root = "directory", self._find_folder(resolved)
            if self._root == repo or self._root.is_relative_to(repo):   # e.g. reached through a link or junction
                raise GSDError(f"dataset folder used through {p} is inside the repository; keep GroceryStoreDataset outside it")
        else:
            try:
                self._zip = zipfile.ZipFile(p)
            except (zipfile.BadZipFile, OSError, ValueError, EOFError) as ex:
                raise GSDError(f"{p.name} is not a readable ZIP file: {ex}") from None
            self.kind, self._names = "zip", set(self._zip.namelist())
            # Same depths as an extracted copy: dataset/ at the top, or one folder down (as in the original ZIP).
            hits = sorted(n[:-len("train.txt")] for n in self._names if _ZIP_DATASET_INDEX.match(n))
            if len(hits) != 1:
                self.close()
                raise GSDError(f"{p.name}: " + ("no dataset/train.txt found" if not hits else
                                                f"more than one dataset folder found: {hits}"))
            self._prefix = hits[0]

    @staticmethod
    def _find_folder(root):
        """dataset/ at the given folder, inside it, or one folder down, with exact letter case (as in a ZIP)."""
        def names(folder):
            try:
                return set(os.listdir(folder))
            except OSError as ex:
                raise GSDError(f"cannot list folder {folder.name}: {ex}") from None

        def is_dataset(d):
            return d.name == "dataset" and d.is_dir() and "train.txt" in names(d)

        def child_has_dataset(sub):                     # unlistable siblings (e.g. system folders) are skipped
            try:
                return sub.is_dir() and "dataset" in set(os.listdir(sub))
            except OSError:
                return False

        top = names(root)
        cands = [root] if is_dataset(root) else []
        cands += [root / "dataset"] if "dataset" in top and is_dataset(root / "dataset") else []
        cands += [root / c / "dataset" for c in sorted(top) if child_has_dataset(root / c) and is_dataset(root / c / "dataset")]
        cands = sorted({c.resolve() for c in cands})
        if len(cands) != 1:
            where = [c.relative_to(root).as_posix() if c.is_relative_to(root) else str(c) for c in cands]
            raise GSDError(f"{root.name}: " + ("no dataset/train.txt found" if not cands else
                                               f"more than one dataset folder found: {where}"))
        return cands[0]

    def describe(self):
        return f"{self.kind} {self.path.name}"

    def has(self, rel):
        if cm.path_problem(rel):
            return False
        if self._zip is not None:
            return self._prefix + rel in self._names
        try:
            if not cm.resolve_inside(self._root, rel).is_file():
                return False
        except ValueError:
            return False
        # Exact letter case, as in a ZIP (Windows file lookups ignore case): check each name in its folder.
        folder = self._root
        try:
            for part in rel.split("/"):
                if folder not in self._listings:
                    self._listings[folder] = set(os.listdir(folder))
                if part not in self._listings[folder]:
                    return False
                folder = folder / part
        except OSError:
            return False
        return True

    def read_bytes(self, rel):
        prob = cm.path_problem(rel)
        if prob:
            raise GSDError(prob)
        if not self.has(rel):                           # same exact-case lookup for ZIP and folder
            raise GSDError(f"{rel} not found in the dataset folder of {self.describe()}")
        try:
            if self._zip is not None:
                return self._zip.read(self._prefix + rel)
            return cm.resolve_inside(self._root, rel).read_bytes()
        except (OSError, ValueError, EOFError, RuntimeError, NotImplementedError, zipfile.BadZipFile, zlib.error,
                lzma.LZMAError) as ex:
            raise GSDError(f"{rel} in {self.describe()} cannot be read: {ex}") from None

    def read_text(self, rel):
        try:
            return self.read_bytes(rel).decode("utf-8-sig")
        except UnicodeDecodeError:
            raise GSDError(f"{rel} is not UTF-8 text") from None

    def close(self):
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def load_classes(src):
    """Return {class_id: GSDClass} from classes.csv, in file order."""
    rows = list(csv.reader(io.StringIO(src.read_text(CLASSES_FILE), newline="")))
    if not rows or [h.strip() for h in rows[0]] != CLASSES_HEADER:
        raise GSDError(f"{CLASSES_FILE} header must be: {','.join(CLASSES_HEADER)}")
    classes, names, problems = {}, set(), []
    for n, row in enumerate(rows[1:], 2):
        if not row and n == len(rows):
            continue
        if len(row) != len(CLASSES_HEADER):
            problems.append(f"line {n}: expected {len(CLASSES_HEADER)} fields, got {len(row)}")
            continue
        name, cid, coarse_name, coarse = (v.strip() for v in row[:4])
        issues = [f"{what} '{v}' is not an integer" for what, v in (("class id", cid), ("coarse id", coarse))
                  if _int(v) is None]
        if not name:
            issues.append("class name is empty")
        elif name in names:
            issues.append(f"duplicate class name '{name}'")
        if _int(cid) is not None and _int(cid) in classes:
            issues.append(f"duplicate class id {cid}")
        if issues:
            problems.append(f"line {n}: " + "; ".join(issues))
            continue
        names.add(name)
        classes[int(cid)] = GSDClass(int(cid), name, int(coarse), coarse_name)
    if problems:
        raise GSDError(f"{CLASSES_FILE}: {len(problems)} problem(s)", problems)
    if not classes:
        raise GSDError(f"{CLASSES_FILE} has no classes")
    return classes


def load_split(src, split, classes, *, check_files=True):
    """Return the images of one GSD split, in index-file order. Raises GSDError listing every bad line.

    With check_files=True (default) every listed image must exist in the dataset (it is not opened)."""
    if split not in SPLIT_FILES:
        raise GSDError(f"unknown split '{split}'; expected one of {list(SPLIT_FILES)}")
    fname = SPLIT_FILES[split]
    folder = fname[:-len(".txt")]
    try:
        text = src.read_text(fname)
    except GSDError as ex:
        raise GSDError(f"index file {fname}: {ex.message}") from None
    if not text.strip():
        raise GSDError(f"index file {fname} has no entries")
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    images, seen, problems = [], {}, []
    for n, raw in enumerate(lines, 1):
        line = raw.rstrip("\r")
        if not line.strip():
            problems.append(f"line {n}: blank line")
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            problems.append(f"line {n}: expected 3 comma-separated fields (path, class id, coarse id), got {len(parts)}")
            continue
        path, cid_s, coarse_s = parts
        issues = []
        path_prob = cm.path_problem(path)
        segments = path.split("/")
        if path_prob:
            issues.append(path_prob)
        elif segments[0] != folder:
            issues.append(f"path '{path}' must start with '{folder}/'")
        elif len(segments) < 3:
            issues.append(f"path '{path}' has no class folder")
        if not path.endswith(".jpg"):
            issues.append(f"path '{path}' is not a .jpg image")
        cid, coarse = _int(cid_s), _int(coarse_s)
        issues += [f"{what} '{v}' is not an integer" for what, v, i in
                   (("class id", cid_s, cid), ("coarse id", coarse_s, coarse)) if i is None]
        cls = classes.get(cid) if cid is not None else None
        if cid is not None and cls is None:
            issues.append(f"class id {cid} is not in {CLASSES_FILE}")
        if cls is not None:
            if coarse is not None and coarse != cls.coarse_id:
                issues.append(f"coarse id {coarse} differs from {cls.coarse_id} for class '{cls.name}' in {CLASSES_FILE}")
            if not path_prob and len(segments) >= 3 and segments[-2] != cls.name:
                issues.append(f"folder '{segments[-2]}' does not match class '{cls.name}' (id {cid})")
        if path in seen:
            issues.append(f"duplicate entry (first at line {seen[path]})")
        else:
            seen[path] = n
        if check_files and not path_prob and not src.has(path):
            issues.append(f"image file is missing: {path}")
        if issues:
            problems.append(f"line {n}: " + "; ".join(issues))
        else:
            images.append(GSDImage(path, split, cid, coarse, cls.name))
    if problems:
        raise GSDError(f"index file {fname}: {len(problems)} problem(s)", problems)
    return images


def load_category_list(config_root, list_id, classes=None):
    """Read configs/categories/<list_id>.csv (row order kept). With `classes`, check every row against classes.csv."""
    if not isinstance(list_id, str) or not cm.LIST_ID_RE.match(list_id) or ".." in list_id:
        raise GSDError(f"'{list_id}' is not a valid category_list_id")
    path = Path(config_root) / "configs" / "categories" / f"{list_id}.csv"
    try:
        data = path.read_bytes()                        # one snapshot: the hash and the names come from these bytes
    except OSError:
        raise GSDError(f"category list '{list_id}' has no category file (configs/categories/{list_id}.csv)") from None
    rows, problems = _parse_category_rows(path.name, data)
    by_name = {c.name: c for c in classes.values()} if classes is not None else None
    names, ids = [], []
    for ln, r in rows or []:
        name, cid = r["class_name"], _int(r["gsd_class_id"])
        if not name:
            problems.append(f"row {ln}: class_name is empty")
        elif name in names:
            problems.append(f"row {ln}: '{name}' is listed more than once")
        if cid is None:
            problems.append(f"row {ln}: gsd_class_id '{r['gsd_class_id']}' is not an integer")
        if by_name is not None and name:
            c = by_name.get(name)
            if c is None:
                problems.append(f"row {ln}: '{name}' is not a GroceryStoreDataset class")
            elif cid is not None and cid != c.class_id:
                problems.append(f"row {ln}: '{name}' has id {c.class_id} in {CLASSES_FILE}, not {cid}")
        names.append(name)
        ids.append(cid)
    if problems:
        raise GSDError(f"category list '{list_id}': {len(problems)} problem(s)", problems)
    return CategoryList(list_id, tuple(names), tuple(ids), hashlib.sha256(data).hexdigest())


def _parse_category_rows(name, data):
    """Strict CSV parse of a category file's bytes (same rules as foundation.common.read_csv)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return [], [f"{name} is not UTF-8 text"]
    rd = csv.DictReader(io.StringIO(text, newline=""))
    if rd.fieldnames != CATEGORY_COLUMNS:
        return [], [f"{name} columns must be exactly: {','.join(CATEGORY_COLUMNS)} (got {','.join(rd.fieldnames or [])})"]
    rows, problems = [], []
    for r in rd:
        if None in r or any(v is None for v in r.values()):
            problems.append(f"row {rd.line_num}: wrong number of cells")
        else:
            rows.append((rd.line_num, r))
    if not rows and not problems:
        problems.append(f"{name} has no data rows")
    return rows, problems


def inventory(images_by_split, category):
    """Count images per split: total, in the category list, out of it, per list class, and absent list classes."""
    names = set(category.names)
    result = {"category_list_id": category.list_id, "splits": {}}
    for split, images in images_by_split.items():
        per_class = {n: 0 for n in category.names}
        for img in images:
            if img.class_name in names:
                per_class[img.class_name] += 1
        in_list = sum(per_class.values())
        result["splits"][split] = {"total": len(images), "in_list": in_list, "out_of_list": len(images) - in_list,
                                   "in_list_per_class": per_class,
                                   "list_classes_absent": [n for n, c in per_class.items() if c == 0]}
    return result


def select_training_images(images_by_split, category, splits=("gsd_train",), subset=None):
    """Return the in-list images of `splits` (index order) that a classifier may train on.

    GSD test, team photos and pilot photos are always refused. `subset` (image IDs, e.g. one fold) restricts
    the result; every ID in it must be an eligible image. How folds are formed is not decided here (PV-10)."""
    splits = tuple(splits)
    if len(set(splits)) != len(splits):
        raise GSDError(f"a split is listed more than once in {list(splits)}")
    for s in splits:
        if s in NEVER_TRAIN:
            raise GSDError(f"the classifier must never train on {s}")
        if s not in SPLIT_FILES:
            raise GSDError(f"'{s}' is not a GroceryStoreDataset split; the classifier never trains on team or pilot photos")
        if s not in images_by_split:
            raise GSDError(f"split {s} was not loaded")
    for s in splits:                                    # each image must really belong to the split it is filed under
        folder = SPLIT_FILES[s][:-len(".txt")] + "/"
        wrong = [img.image_id for img in images_by_split[s] if img.split != s or not img.image_id.startswith(folder)]
        if wrong:
            raise GSDError(f"{len(wrong)} image(s) filed under {s} are not from {s}; the classifier never trains on "
                           f"gsd_test, team or pilot photos", wrong[:20])
    names = set(category.names)
    eligible = [img for s in splits for img in images_by_split[s] if img.class_name in names]
    if subset is None:
        return eligible
    if isinstance(subset, (str, bytes)):
        raise GSDError("the training subset must be a collection of image IDs, not a single string")
    wanted = list(subset)
    try:
        unique = set(wanted)
    except TypeError:
        raise GSDError("the training subset must be a collection of image IDs (strings)") from None
    if len(unique) != len(wanted):
        raise GSDError("the training subset lists an image more than once")
    bad = sorted(set(wanted) - {img.image_id for img in eligible})
    if bad:
        raise GSDError(f"{len(bad)} subset image(s) are not eligible training images "
                       f"(in-list images of {', '.join(splits)})", bad[:20])
    keep = set(wanted)
    return [img for img in eligible if img.image_id in keep]


def _parse_expect(text):
    """Parse --expect-in-list. An empty string means no expectations; every listed entry must be valid."""
    expect = {}
    if not text.strip():
        return expect
    for part in (p.strip() for p in text.split(",")):
        if not part:
            raise ValueError("--expect-in-list has an empty entry (check for doubled or trailing commas)")
        split, sep, value = (s.strip() for s in part.partition("="))
        if not sep or split not in SPLIT_FILES or _int(value) is None:
            raise ValueError(f"--expect-in-list entry '{part}' must be <split>=<count> with split in {list(SPLIT_FILES)}")
        if split in expect:
            raise ValueError(f"--expect-in-list gives {split} more than once")
        expect[split] = int(value)
    return expect


def main(argv=None):
    ap = argparse.ArgumentParser(description="A1 GroceryStoreDataset inventory: read-only image counts per split, "
                                             "in and out of a category list.")
    ap.add_argument("--gsd", required=True, help="the GroceryStoreDataset ZIP, or an extracted copy, outside this repository")
    ap.add_argument("--category-list", required=True, help="category_list_id, e.g. K37-draft")
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT), help="folder holding configs/categories (default: this repository)")
    ap.add_argument("--expect-in-list", default="", help="e.g. gsd_train=1328,gsd_val=158,gsd_test=1291")
    ap.add_argument("--no-file-check", action="store_true", help="read the index files only; do not confirm each image exists")
    ap.add_argument("--json", action="store_true", help="print the inventory as JSON")
    a = ap.parse_args(argv)
    rep = cm.Report()

    def fail(check, ex):
        rep.error(check, ex.message)
        for p in ex.problems[:MAX_PRINTED_PROBLEMS]:
            rep.error(check, p)
        if len(ex.problems) > MAX_PRINTED_PROBLEMS:
            rep.error(check, f"... and {len(ex.problems) - MAX_PRINTED_PROBLEMS} more")
        return rep.finish(sys.stderr if a.json else None)

    try:
        expect = _parse_expect(a.expect_in_list)
    except ValueError as ex:
        rep.error("A1.arguments", str(ex))
        return rep.finish(sys.stderr if a.json else None)
    try:
        with GSDSource(a.gsd) as src:
            where = src.describe()
            classes = load_classes(src)
            images = {s: load_split(src, s, classes, check_files=not a.no_file_check) for s in SPLIT_FILES}
    except GSDError as ex:
        return fail("A1.dataset", ex)
    try:
        category = load_category_list(a.config_root, a.category_list, classes)
    except GSDError as ex:
        return fail("A1.category_list", ex)

    inv = inventory(images, category)
    for split, want in expect.items():
        got = inv["splits"][split]["in_list"]
        if got != want:
            rep.error("A1.count_check", f"{split}: expected {want} in-list images, found {got}")
    if a.json:
        print(json.dumps(inv, indent=2))
        return rep.finish(sys.stderr) if rep.errors else 0
    print(f"GroceryStoreDataset ({where}): {len(classes)} classes; category list {category.list_id} "
          f"({len(category.names)} classes)")
    for split, v in inv["splits"].items():
        absent = f"; list classes with no images: {', '.join(v['list_classes_absent'])}" if v["list_classes_absent"] else ""
        print(f"{split}: {v['total']} images, {v['in_list']} in list {category.list_id}, {v['out_of_list']} out of list{absent}")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
