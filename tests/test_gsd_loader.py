"""Tests for the GroceryStoreDataset loader (src/classifier/gsd.py), workstream A1.

Every test builds a tiny synthetic dataset (same layout as the real ZIP, placeholder bytes instead of
photos) in a temporary folder. No real dataset image is read or written.

Optional real-data count check: set VG_GSD_PATH to the local GroceryStoreDataset ZIP (or an extracted
copy, outside the repository). The check then reads only the index files and confirms the K37-draft
counts from the project plan. Without the variable it is skipped."""
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from classifier import gsd                              # noqa: E402

HEADER = ("Class Name (str),Class ID (int),Coarse Class Name (str),Coarse Class ID (int),"
          "Iconic Image Path (str),Product Description Path (str)")
# (class name, class id, coarse name, coarse id, folder under the split)
CLASSES = [("Golden-Delicious", 0, "Apple", 0, "Fruit/Apple/Golden-Delicious"),
           ("Banana", 6, "Banana", 3, "Fruit/Banana"),
           ("Kiwi", 7, "Kiwi", 4, "Fruit/Kiwi"),
           ("Arla-Standard-Milk", 50, "Milk", 30, "Packages/Milk/Arla-Standard-Milk")]
FOLDER = {c[0]: c[4] for c in CLASSES}
IDS = {c[0]: (c[1], c[3]) for c in CLASSES}
# images per split and class
COUNTS = {"train": {"Golden-Delicious": 3, "Banana": 2, "Kiwi": 1, "Arla-Standard-Milk": 2},
          "val": {"Golden-Delicious": 1, "Arla-Standard-Milk": 1},
          "test": {"Golden-Delicious": 2, "Banana": 1, "Kiwi": 1, "Arla-Standard-Milk": 1}}
LIST_ID = "FXG-a"
LIST_ROWS = [("Golden-Delicious", 0), ("Banana", 6), ("Kiwi", 7)]


def index_lines(split):
    lines = []
    for name, n in COUNTS[split].items():
        cid, coarse = IDS[name]
        lines += [f"{split}/{FOLDER[name]}/{name}_{i:03d}.jpg, {cid}, {coarse}" for i in range(1, n + 1)]
    return lines


def dataset_files(index_override=None, classes_text=None, drop=()):
    """Return {path relative to the dataset folder: bytes} for a synthetic dataset."""
    files = {"classes.csv": (classes_text if classes_text is not None else "\r\n".join(
        [HEADER] + [f"{n},{cid},{cn},{cc},/iconic/{n}.jpg,/iconic/{n}.txt" for n, cid, cn, cc, _ in CLASSES]) + "\r\n"
    ).encode("utf-8")}
    for split in COUNTS:
        lines = (index_override or {}).get(split, index_lines(split))
        files[f"{split}.txt"] = ("\n".join(lines) + "\n").encode("utf-8")
        for line in index_lines(split):
            files[line.split(",")[0]] = b"placeholder image bytes"
    for d in drop:
        files.pop(d, None)
    return files


class GSDTestCase(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.config = self.tmp / "config_root"
        (self.config / "configs" / "categories").mkdir(parents=True)
        self.write_list(LIST_ID, LIST_ROWS)

    def tearDown(self):
        self._tmp.cleanup()

    def write_list(self, list_id, rows, header="class_name,gsd_class_id"):
        text = "\n".join([header] + [f"{n},{i}" for n, i in rows]) + "\n"
        (self.config / "configs" / "categories" / f"{list_id}.csv").write_bytes(text.encode("utf-8"))

    def make_zip(self, files=None, prefix="GroceryStoreDataset-master/dataset/", name="gsd.zip"):
        path = self.tmp / name
        with zipfile.ZipFile(path, "w") as z:
            for rel, data in (files or dataset_files()).items():
                z.writestr(prefix + rel, data)
        return path

    def make_dir(self, files=None, name="extracted"):
        root = self.tmp / name
        for rel, data in (files or dataset_files()).items():
            p = root / "GroceryStoreDataset-master" / "dataset" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        return root

    def load_all(self, path, **kw):
        with gsd.GSDSource(path) as src:
            classes = gsd.load_classes(src)
            return {s: gsd.load_split(src, s, classes, **kw) for s in gsd.SPLIT_FILES}, classes

    def problems(self, ctx):
        return "\n".join(ctx.exception.problems)


class LoadingTest(GSDTestCase):

    def test_zip_and_extracted_copy_give_identical_results(self):
        from_zip, _ = self.load_all(self.make_zip())
        from_dir, _ = self.load_all(self.make_dir())
        self.assertEqual(from_zip, from_dir)
        self.assertEqual([len(from_zip[s]) for s in gsd.SPLIT_FILES], [8, 2, 5])

    def test_image_ids_are_index_paths_and_splits_are_preserved(self):
        images, _ = self.load_all(self.make_zip())
        first = images["gsd_train"][0]
        self.assertEqual(first.image_id, "train/Fruit/Apple/Golden-Delicious/Golden-Delicious_001.jpg")
        self.assertEqual((first.split, first.class_name, first.class_id, first.coarse_id),
                         ("gsd_train", "Golden-Delicious", 0, 0))
        for split, items in images.items():
            folder = gsd.SPLIT_FILES[split][:-4]
            self.assertTrue(all(i.split == split and i.image_id.startswith(folder + "/") for i in items))

    def test_index_order_is_kept(self):
        images, _ = self.load_all(self.make_zip())
        self.assertEqual([i.image_id for i in images["gsd_test"]], [l.split(",")[0] for l in index_lines("test")])

    def test_crlf_index_files_are_accepted(self):
        files = dataset_files()
        files["val.txt"] = files["val.txt"].replace(b"\n", b"\r\n")
        images, _ = self.load_all(self.make_zip(files))
        self.assertEqual(len(images["gsd_val"]), 2)

    def test_zip_without_a_top_level_folder_is_found(self):
        images, _ = self.load_all(self.make_zip(prefix="dataset/"))
        self.assertEqual(len(images["gsd_train"]), 8)

    def test_reading_never_modifies_the_source(self):
        path = self.make_zip()
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        self.load_all(path)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_reading_never_modifies_an_extracted_copy(self):
        root = self.make_dir()
        tree = lambda: sorted((p.relative_to(root).as_posix(), p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                              for p in root.rglob("*") if p.is_file())
        before = tree()
        self.load_all(root)
        self.assertEqual(tree(), before)

    def test_zip_and_directory_find_the_dataset_folder_at_the_same_depths(self):
        nested = {f"x/y/dataset/{k}": v for k, v in dataset_files().items()}
        with self.assertRaisesRegex(gsd.GSDError, "no dataset/train.txt"):
            gsd.GSDSource(self.make_zip(nested, prefix=""))
        root = self.tmp / "nested"
        for rel, data in nested.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
        with self.assertRaisesRegex(gsd.GSDError, "no dataset/train.txt"):
            gsd.GSDSource(root)

    def test_directory_mode_requires_exact_letter_case_like_a_zip(self):
        files = dataset_files()
        root = self.tmp / "cased"
        for rel, data in files.items():
            p = root / "GroceryStoreDataset-master" / "Dataset" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        with self.assertRaisesRegex(gsd.GSDError, "no dataset/train.txt"):
            gsd.GSDSource(root)
        with gsd.GSDSource(self.make_dir()) as src, self.assertRaisesRegex(gsd.GSDError, "not found"):
            src.read_bytes("train/fruit/banana/banana_001.jpg")

    def test_corrupt_zip_member_is_reported_cleanly(self):
        path = self.make_zip()
        data = bytearray(path.read_bytes())
        i = data.find(b"Golden-Delicious,0,Apple")
        data[i] = ord("X")                                   # stored member: CRC no longer matches
        path.write_bytes(bytes(data))
        with gsd.GSDSource(path) as src, self.assertRaisesRegex(gsd.GSDError, "cannot be read"):
            gsd.load_classes(src)

    def test_image_bytes_can_be_read_from_zip_and_directory(self):
        for path in (self.make_zip(), self.make_dir()):
            with gsd.GSDSource(path) as src:
                classes = gsd.load_classes(src)
                img = gsd.load_split(src, "gsd_val", classes)[0]
                self.assertEqual(src.read_bytes(img.image_id), b"placeholder image bytes")


class SourceErrorTest(GSDTestCase):

    def test_missing_path_is_reported(self):
        with self.assertRaisesRegex(gsd.GSDError, "does not exist"):
            gsd.GSDSource(self.tmp / "nope.zip")

    def test_file_that_is_not_a_zip_is_reported(self):
        p = self.tmp / "fake.zip"
        p.write_bytes(b"not a zip")
        with self.assertRaisesRegex(gsd.GSDError, "not a readable ZIP"):
            gsd.GSDSource(p)

    def test_dataset_folder_not_found(self):
        p = self.make_zip({"readme.txt": b"x"}, prefix="other/")
        with self.assertRaisesRegex(gsd.GSDError, "no dataset/train.txt"):
            gsd.GSDSource(p)

    def test_unlistable_sibling_folder_does_not_hide_the_dataset(self):
        root = self.make_dir()
        (root / "System Volume Information").mkdir()
        real_listdir = os.listdir

        def denied(path):
            if Path(path).name == "System Volume Information":
                raise PermissionError("access denied")
            return real_listdir(path)
        with mock.patch.object(gsd.os, "listdir", denied):
            images, _ = self.load_all(root)
        self.assertEqual(len(images["gsd_train"]), 8)

    def test_ambiguous_directory_error_names_where_the_copies_are(self):
        root = self.make_dir()
        for rel, data in dataset_files().items():
            (root / "dataset" / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / "dataset" / rel).write_bytes(data)
        with self.assertRaisesRegex(gsd.GSDError, "GroceryStoreDataset-master"):
            gsd.GSDSource(root)

    def test_corrupt_lzma_member_is_reported_cleanly(self):
        path = self.tmp / "lzma.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_LZMA) as z:
            for rel, data in dataset_files().items():
                z.writestr("GroceryStoreDataset-master/dataset/" + rel, data)
        with zipfile.ZipFile(path) as z:
            info = z.getinfo("GroceryStoreDataset-master/dataset/classes.csv")
        data = bytearray(path.read_bytes())
        start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        for k in range(start + 10, start + info.compress_size - 4):
            data[k] ^= 0x5A                                  # damage the compressed stream
        path.write_bytes(bytes(data))
        with gsd.GSDSource(path) as src, self.assertRaisesRegex(gsd.GSDError, "cannot be read"):
            gsd.load_classes(src)

    def test_two_dataset_folders_are_ambiguous(self):
        path = self.tmp / "two.zip"
        with zipfile.ZipFile(path, "w") as z:
            for pre in ("a/dataset/", "b/dataset/"):
                z.writestr(pre + "train.txt", "x\n")
        with self.assertRaisesRegex(gsd.GSDError, "more than one"):
            gsd.GSDSource(path)

    def test_dataset_inside_the_repository_is_refused(self):
        with self.assertRaisesRegex(gsd.GSDError, "inside the repository"):
            gsd.GSDSource(self.make_dir(), repo_root=self.tmp)
        with self.assertRaisesRegex(gsd.GSDError, "inside the repository"):
            gsd.GSDSource(self.make_zip(), repo_root=self.tmp)

    def test_top_level_link_into_the_repository_is_refused(self):
        repo = self.tmp / "repo"
        real = self.make_dir(name="repo/inside")
        link = self.tmp / "link"
        try:
            os.symlink(real, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            try:
                import _winapi
                _winapi.CreateJunction(str(real), str(link))
            except (ImportError, AttributeError, OSError):
                self.skipTest("this system cannot create directory links")
        with self.assertRaisesRegex(gsd.GSDError, "inside the repository"):
            gsd.GSDSource(link, repo_root=repo)

    def test_dataset_folder_reached_through_a_link_into_the_repository_is_refused(self):
        repo = self.tmp / "repo"
        real = self.make_dir(name="repo/inside")                 # dataset stored inside the "repository"
        outer = self.tmp / "outer"
        outer.mkdir()
        src, dst = real / "GroceryStoreDataset-master", outer / "GroceryStoreDataset-master"
        try:
            os.symlink(src, dst, target_is_directory=True)
        except (OSError, NotImplementedError):
            try:                                                 # Windows without symlink rights: use a junction
                import _winapi
                _winapi.CreateJunction(str(src), str(dst))
            except (ImportError, AttributeError, OSError):
                self.skipTest("this system cannot create directory links")
        with self.assertRaisesRegex(gsd.GSDError, "inside the repository"):
            gsd.GSDSource(outer, repo_root=repo)

    def test_missing_index_file_is_reported(self):
        with gsd.GSDSource(self.make_zip(dataset_files(drop=("val.txt",)))) as src:
            classes = gsd.load_classes(src)
            with self.assertRaisesRegex(gsd.GSDError, "val.txt"):
                gsd.load_split(src, "gsd_val", classes)

    def test_unknown_split_name_is_refused(self):
        with gsd.GSDSource(self.make_zip()) as src:
            with self.assertRaisesRegex(gsd.GSDError, "unknown split"):
                gsd.load_split(src, "team_dev", gsd.load_classes(src))


class ClassesFileTest(GSDTestCase):

    def check_bad(self, text, pattern):
        with gsd.GSDSource(self.make_zip(dataset_files(classes_text=text))) as src:
            with self.assertRaises(gsd.GSDError) as ctx:
                gsd.load_classes(src)
        self.assertRegex(str(ctx.exception) + "\n" + self.problems(ctx), pattern)

    def test_wrong_header(self):
        self.check_bad("a,b\nGolden-Delicious,0\n", "header")

    def test_duplicate_class_id_and_bad_integer(self):
        rows = [HEADER, "Golden-Delicious,0,Apple,0,x,y", "Banana,0,Banana,3,x,y", "Kiwi,seven,Kiwi,4,x,y"]
        self.check_bad("\n".join(rows) + "\n", r"(?s)duplicate class id 0.*not an integer")

    def test_missing_classes_file(self):
        with gsd.GSDSource(self.make_zip(dataset_files(drop=("classes.csv",)))) as src:
            with self.assertRaisesRegex(gsd.GSDError, "classes.csv"):
                gsd.load_classes(src)


class MalformedIndexTest(GSDTestCase):
    """Every malformed or unexpected entry is reported with its line number; nothing is skipped silently."""

    def check(self, bad_line, pattern, split="train", check_files=True):
        lines = index_lines(split)
        lines.insert(1, bad_line)
        with gsd.GSDSource(self.make_zip(dataset_files({split: lines}))) as src:
            classes = gsd.load_classes(src)
            with self.assertRaises(gsd.GSDError) as ctx:
                gsd.load_split(src, "gsd_" + split, classes, check_files=check_files)
        self.assertRegex(self.problems(ctx), "line 2: .*" + pattern)

    def test_wrong_number_of_fields(self):
        self.check("train/Fruit/Banana/Banana_009.jpg, 6", "3 comma-separated fields")

    def test_non_integer_id(self):
        self.check("train/Fruit/Banana/Banana_009.jpg, six, 3", "not an integer")

    def test_unknown_class_id(self):
        self.check("train/Fruit/Banana/Banana_009.jpg, 99, 3", "class id 99 is not in classes.csv")

    def test_coarse_id_disagrees_with_classes_file(self):
        self.check("train/Fruit/Banana/Banana_009.jpg, 6, 4", "coarse id 4")

    def test_folder_does_not_match_class(self):
        self.check("train/Fruit/Kiwi/Kiwi_009.jpg, 6, 3", "folder 'Kiwi' does not match class 'Banana'")

    def test_path_from_another_split(self):
        self.check("test/Fruit/Banana/Banana_009.jpg, 6, 3", "must start with 'train/'")

    def test_unsafe_paths(self):
        self.check("train/../Fruit/Banana/Banana_009.jpg, 6, 3", "'\\.\\.'")
        self.check("/train/Fruit/Banana/Banana_009.jpg, 6, 3", "absolute")
        self.check("train\\Fruit\\Banana\\Banana_009.jpg, 6, 3", "backslash")

    def test_unexpected_file_type(self):
        self.check("train/Fruit/Banana/Banana_009.png, 6, 3", "not a .jpg")
        self.check("train/Fruit/Banana/Banana_009.JPG, 6, 3", "not a .jpg")

    def test_duplicate_entry(self):
        self.check(index_lines("train")[0], "duplicate entry")

    def test_blank_line_inside_the_file(self):
        self.check("", "blank line")

    def test_listed_image_missing_from_the_dataset(self):
        self.check("train/Fruit/Banana/Banana_099.jpg, 6, 3", "image file is missing")

    def test_file_name_case_must_match_in_directory_mode_as_in_zip_mode(self):
        files = dataset_files()
        name = "train/Fruit/Banana/Banana_001.jpg"
        files[name.replace("Banana_001", "banana_001")] = files.pop(name)
        for path in (self.make_zip(files), self.make_dir(files)):
            with gsd.GSDSource(path) as src, self.assertRaises(gsd.GSDError) as ctx:
                gsd.load_split(src, "gsd_train", gsd.load_classes(src))
            self.assertRegex(self.problems(ctx), "image file is missing: " + name)

    def test_file_check_can_be_disabled_for_index_only_inventory(self):
        lines = index_lines("train") + ["train/Fruit/Banana/Banana_099.jpg, 6, 3"]
        with gsd.GSDSource(self.make_zip(dataset_files({"train": lines}))) as src:
            got = gsd.load_split(src, "gsd_train", gsd.load_classes(src), check_files=False)
        self.assertEqual(len(got), 9)

    def test_empty_index_file(self):
        with gsd.GSDSource(self.make_zip(dataset_files({"val": []}))) as src:
            with self.assertRaisesRegex(gsd.GSDError, "no entries"):
                gsd.load_split(src, "gsd_val", gsd.load_classes(src))

    def test_all_problems_are_collected(self):
        lines = index_lines("train") + ["x", "train/Fruit/Banana/Banana_009.jpg, 99, 3"]
        with gsd.GSDSource(self.make_zip(dataset_files({"train": lines}))) as src:
            with self.assertRaises(gsd.GSDError) as ctx:
                gsd.load_split(src, "gsd_train", gsd.load_classes(src))
        self.assertEqual(len(ctx.exception.problems), 2)


class CategoryListTest(GSDTestCase):

    def classes(self):
        with gsd.GSDSource(self.make_zip()) as src:
            return gsd.load_classes(src)

    def test_list_is_read_in_row_order(self):
        cat = gsd.load_category_list(self.config, LIST_ID, self.classes())
        self.assertEqual((cat.list_id, cat.names, cat.gsd_ids),
                         (LIST_ID, ("Golden-Delicious", "Banana", "Kiwi"), (0, 6, 7)))

    def test_unknown_or_path_like_list_id(self):
        with self.assertRaisesRegex(gsd.GSDError, "no category file"):
            gsd.load_category_list(self.config, "NOPE", self.classes())
        for bad in ("../x", "a/b", ""):
            with self.assertRaisesRegex(gsd.GSDError, "not a valid category_list_id"):
                gsd.load_category_list(self.config, bad, self.classes())

    def test_class_not_in_dataset_or_wrong_id(self):
        self.write_list("BAD", [("Golden-Delicious", 1), ("Dragonfruit", 90)])
        with self.assertRaises(gsd.GSDError) as ctx:
            gsd.load_category_list(self.config, "BAD", self.classes())
        self.assertRegex(self.problems(ctx), r"(?s)Golden-Delicious.*has id 0.*Dragonfruit.*not a GroceryStoreDataset class")

    def test_duplicate_name_and_bad_header(self):
        self.write_list("DUP", [("Banana", 6), ("Banana", 6)])
        with self.assertRaisesRegex(gsd.GSDError, "more than once"):
            gsd.load_category_list(self.config, "DUP", self.classes())
        self.write_list("HDR", [("Banana", 6)], header="name,id")
        with self.assertRaisesRegex(gsd.GSDError, "columns must be exactly"):
            gsd.load_category_list(self.config, "HDR", self.classes())

    def test_repository_k37_draft_matches_the_dataset_ids_used_by_the_plan(self):
        cat = gsd.load_category_list(REPO, "K37-draft")
        self.assertEqual(len(cat.names), 37)
        self.assertEqual(cat.names[0], "Golden-Delicious")


class InventoryAndSelectionTest(GSDTestCase):

    def setUp(self):
        super().setUp()
        self.images, classes = self.load_all(self.make_zip())
        self.cat = gsd.load_category_list(self.config, LIST_ID, classes)

    def test_counts_in_and_out_of_list_per_split(self):
        inv = gsd.inventory(self.images, self.cat)
        got = {s: (v["total"], v["in_list"], v["out_of_list"]) for s, v in inv["splits"].items()}
        self.assertEqual(got, {"gsd_train": (8, 6, 2), "gsd_val": (2, 1, 1), "gsd_test": (5, 4, 1)})
        self.assertEqual(inv["splits"]["gsd_val"]["list_classes_absent"], ["Banana", "Kiwi"])
        self.assertEqual(inv["splits"]["gsd_train"]["in_list_per_class"],
                         {"Golden-Delicious": 3, "Banana": 2, "Kiwi": 1})

    def test_training_selection_keeps_in_list_train_images_in_index_order(self):
        sel = gsd.select_training_images(self.images, self.cat)
        self.assertEqual(len(sel), 6)
        self.assertTrue(all(i.split == "gsd_train" and i.class_name in self.cat.names for i in sel))

    def test_training_on_gsd_test_or_team_splits_is_refused(self):
        for splits in (("gsd_test",), ("gsd_train", "gsd_test"), ("team_dev",), ("pilot",)):
            with self.assertRaisesRegex(gsd.GSDError, "never|not a GroceryStoreDataset"):
                gsd.select_training_images(self.images, self.cat, splits=splits)

    def test_subset_given_as_a_single_string_is_refused(self):
        with self.assertRaisesRegex(gsd.GSDError, "collection of image IDs"):
            gsd.select_training_images(self.images, self.cat, subset="train/Fruit/Banana/Banana_001.jpg")

    def test_images_filed_under_the_wrong_split_key_are_refused(self):
        mixed = {"gsd_train": self.images["gsd_test"]}
        with self.assertRaisesRegex(gsd.GSDError, "never|not from gsd_train"):
            gsd.select_training_images(mixed, self.cat)

    def test_repeated_split_names_are_refused(self):
        with self.assertRaisesRegex(gsd.GSDError, "more than once"):
            gsd.select_training_images(self.images, self.cat, splits=("gsd_train", "gsd_train"))

    def test_fold_subset_must_come_from_the_eligible_images(self):
        eligible = [i.image_id for i in gsd.select_training_images(self.images, self.cat)]
        sub = gsd.select_training_images(self.images, self.cat, subset=eligible[:2])
        self.assertEqual([i.image_id for i in sub], eligible[:2])
        with self.assertRaisesRegex(gsd.GSDError, "not eligible"):
            gsd.select_training_images(self.images, self.cat, subset=[self.images["gsd_test"][0].image_id])


class ExpectationParsingTest(unittest.TestCase):
    """--expect-in-list: every entry is <split>=<count>; repeats and empty entries are refused, not ignored."""

    def test_valid_entries_and_spaces_around_them(self):
        self.assertEqual(gsd._parse_expect(""), {})
        self.assertEqual(gsd._parse_expect(" gsd_train = 1328 , gsd_val=158 "), {"gsd_train": 1328, "gsd_val": 158})

    def test_refused_entries(self):
        for text, pattern in (("gsd_train=1,gsd_train=1328", "gsd_train more than once"),
                              ("gsd_train=1328,,gsd_val=158", "empty entry"),
                              ("gsd_train=1328,", "empty entry"),
                              (",", "empty entry"),
                              ("gsd_train", "must be <split>=<count>"),
                              ("gsd_train=", "must be <split>=<count>"),
                              ("gsd_train=-1", "must be <split>=<count>"),
                              ("gsd_train=1328=5", "must be <split>=<count>"),
                              ("train=1328", "must be <split>=<count>")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, pattern):
                gsd._parse_expect(text)


class CommandLineTest(GSDTestCase):

    def run_cli(self, *args):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "src" / "classifier" / "gsd.py"), *args],
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def test_inventory_report_and_expected_counts(self):
        code, out = self.run_cli("--gsd", str(self.make_zip()), "--category-list", LIST_ID,
                                 "--config-root", str(self.config), "--expect-in-list", "gsd_train=6,gsd_val=1,gsd_test=4")
        self.assertEqual(code, 0, out)
        self.assertIn("gsd_train: 8 images, 6 in list FXG-a, 2 out of list", out)
        self.assertIn("RESULT: PASS", out)

    def test_count_mismatch_fails(self):
        code, out = self.run_cli("--gsd", str(self.make_zip()), "--category-list", LIST_ID,
                                 "--config-root", str(self.config), "--expect-in-list", "gsd_train=7")
        self.assertEqual(code, 1)
        self.assertIn("ERROR [A1.count_check] gsd_train: expected 7 in-list images, found 6", out)

    def test_malformed_dataset_fails_cleanly_without_traceback(self):
        lines = index_lines("train") + ["broken line"]
        code, out = self.run_cli("--gsd", str(self.make_zip(dataset_files({"train": lines}))),
                                 "--category-list", LIST_ID, "--config-root", str(self.config))
        self.assertEqual(code, 1)
        self.assertIn("ERROR [A1.dataset]", out)
        self.assertNotIn("Traceback", out)

    def test_bad_expectation_syntax_fails_cleanly(self):
        code, out = self.run_cli("--gsd", str(self.make_zip()), "--category-list", LIST_ID,
                                 "--config-root", str(self.config), "--expect-in-list", "train=abc")
        self.assertEqual(code, 1)
        self.assertNotIn("Traceback", out)

    def test_repeated_split_expectation_is_refused_not_overwritten(self):
        code, out = self.run_cli("--gsd", str(self.make_zip()), "--category-list", LIST_ID,
                                 "--config-root", str(self.config), "--expect-in-list", "gsd_train=1,gsd_train=6")
        self.assertEqual(code, 1)
        self.assertIn("ERROR [A1.arguments] --expect-in-list gives gsd_train more than once", out)
        self.assertNotIn("RESULT: PASS", out)

    def test_missing_dataset_and_unknown_list_fail_cleanly(self):
        for args, check in ((("--gsd", str(self.tmp / "nope.zip"), "--category-list", LIST_ID), "A1.dataset"),
                            (("--gsd", str(self.make_zip()), "--category-list", "NOPE"), "A1.category_list")):
            code, out = self.run_cli(*args, "--config-root", str(self.config))
            self.assertEqual(code, 1, out)
            self.assertIn(f"ERROR [{check}]", out)
            self.assertNotIn("Traceback", out)

    def test_json_mode_keeps_errors_off_stdout(self):
        p = subprocess.run([sys.executable, "-I", "-B", str(REPO / "src" / "classifier" / "gsd.py"), "--gsd",
                            str(self.make_zip()), "--category-list", LIST_ID, "--config-root", str(self.config),
                            "--json", "--expect-in-list", "gsd_train=1,gsd_train=2"], capture_output=True, text=True)
        self.assertEqual((p.returncode, p.stdout), (1, ""))
        self.assertIn("ERROR [A1.arguments]", p.stderr)

    def test_json_output(self):
        import json
        code, out = self.run_cli("--gsd", str(self.make_zip()), "--category-list", LIST_ID,
                                 "--config-root", str(self.config), "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["splits"]["gsd_test"]["in_list"], 4)


@unittest.skipUnless(os.environ.get("VG_GSD_PATH"), "VG_GSD_PATH is not set; real-dataset count check not run")
class RealDatasetCountTest(unittest.TestCase):
    """Read-only: reads only the index files of the real dataset (no image is opened)."""

    def test_k37_draft_counts_match_the_plan(self):
        with gsd.GSDSource(os.environ["VG_GSD_PATH"]) as src:
            classes = gsd.load_classes(src)
            self.assertEqual(len(classes), 81)
            images = {s: gsd.load_split(src, s, classes) for s in gsd.SPLIT_FILES}
        inv = gsd.inventory(images, gsd.load_category_list(REPO, "K37-draft", classes))
        got = {s: (v["total"], v["in_list"], v["out_of_list"]) for s, v in inv["splits"].items()}
        self.assertEqual(got, {"gsd_train": (2640, 1328, 1312), "gsd_val": (296, 158, 138),
                               "gsd_test": (2485, 1291, 1194)})
        self.assertEqual(inv["splits"]["gsd_val"]["list_classes_absent"],
                         ["Red-Delicious", "Anjou", "Garlic", "Green-Bell-Pepper", "Regular-Tomato"])


if __name__ == "__main__":
    unittest.main()
