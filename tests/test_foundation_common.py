"""Unit tests for the shared foundation helpers (paths, run IDs, strict CSV, images, npz)."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402
from foundation import common, images                 # noqa: E402


def jpeg_bytes(seed=1, size=(64, 48), **save_kw):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90, **save_kw)
    return buf.getvalue()


class RunIdTests(unittest.TestCase):
    def test_valid_run_id_for_its_stage(self):
        self.assertIsNone(common.run_id_problem("rel-20261201-130000-b001", "reliability"))

    def test_code_must_match_stage(self):
        self.assertIn("does not match stage", common.run_id_problem("inf-20261201-130000-b001", "reliability"))

    def test_malformed_run_ids(self):
        for bad in ("rel-2026121-130000-b001", "rel-20261201-130000-B001", "xyz-20261201-130000-b001", ""):
            self.assertIsNotNone(common.run_id_problem(bad), bad)


class PathTests(unittest.TestCase):
    def test_accepts_plain_relative_paths(self):
        for ok in ("outputs/inference/x/predictions.csv", "configs/approvals/a.csv", "a.txt"):
            self.assertIsNone(common.path_problem(ok), ok)

    def test_rejects_absolute_traversal_and_backslash_paths(self):
        for bad in ("/abs/x", "C:/x", "C:\\x", "\\\\srv\\share\\x", "~/x", "a/../b", "a\\b", "a//b", "", "./a", "..", "x/"):
            self.assertIsNotNone(common.path_problem(bad), repr(bad))

    def test_resolve_inside_stays_within_root(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(common.resolve_inside(Path(d), "a/b.txt"), (Path(d) / "a/b.txt").resolve())
            with self.assertRaises(ValueError):
                common.resolve_inside(Path(d), "../escape.txt")


class StrictCsvTests(unittest.TestCase):
    COLS = ["a", "b", "c"]

    def read(self, text_bytes):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.csv"
            p.write_bytes(text_bytes)
            rep = common.Report()
            rows = common.read_csv(p, self.COLS, rep, "T")
            return rows, rep

    def test_exact_header_and_rows(self):
        rows, rep = self.read(b"a,b,c\n1,2,3\n")
        self.assertFalse(rep.errors)
        self.assertEqual(rows, [(2, {"a": "1", "b": "2", "c": "3"})])

    def test_utf8_bom_is_accepted(self):
        rows, rep = self.read(b"\xef\xbb\xbfa,b,c\n1,2,3\n")
        self.assertFalse(rep.errors)

    def test_reordered_header_fails(self):
        rows, rep = self.read(b"b,a,c\n1,2,3\n")
        self.assertIsNone(rows)
        self.assertTrue(rep.has("T.header"))

    def test_extra_or_missing_cells_fail_with_row_number(self):
        _, rep = self.read(b"a,b,c\n1,2,3,4\n1,2\n")
        msgs = [m for c, m in rep.errors if c == "T.malformed_row"]
        self.assertEqual(len(msgs), 2)
        self.assertIn("row 2", msgs[0])
        self.assertIn("row 3", msgs[1])

    def test_non_utf8_fails(self):
        rows, rep = self.read("a,b,c\n1,\u20132,3\n".encode("cp1252"))
        self.assertIsNone(rows)
        self.assertTrue(rep.has("T.encoding"))

    def test_no_data_rows_fails(self):
        rows, rep = self.read(b"a,b,c\n")
        self.assertTrue(rep.has("T.no_rows"))


class ParseTests(unittest.TestCase):
    def test_booleans_are_lowercase_true_false(self):
        self.assertIs(common.parse_bool("true"), True)
        self.assertIs(common.parse_bool("false"), False)
        for bad in ("True", "1", "", "yes"):
            self.assertIsNone(common.parse_bool(bad))

    def test_floats_must_be_finite(self):
        self.assertEqual(common.parse_float("0.25"), 0.25)
        for bad in ("nan", "inf", "", "x"):
            self.assertIsNone(common.parse_float(bad))

    def test_dates_must_exist(self):
        self.assertTrue(common.valid_date("2026-12-02"))
        for bad in ("2026-02-30", "2026-1-2", "02/12/2026"):
            self.assertFalse(common.valid_date(bad))

    def test_same_person_ignores_case_spaces_and_dots(self):
        self.assertTrue(common.same_person("T.J.", "tj"))
        self.assertTrue(common.same_person("AB", "a b"))
        self.assertFalse(common.same_person("AB", "CD"))


class ImageTests(unittest.TestCase):
    def test_clean_jpeg_passes(self):
        self.assertEqual(images.check_image_bytes(jpeg_bytes()), ([], []))

    def test_truncated_jpeg_fails_decode(self):
        b = jpeg_bytes()
        errs, _ = images.check_image_bytes(b[: len(b) // 2])
        self.assertTrue(errs and "does not fully decode" in errs[0])

    def test_png_named_jpg_fails(self):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, "PNG")
        errs, _ = images.check_image_bytes(buf.getvalue())
        self.assertTrue(errs and "looks PNG" in errs[0])

    def test_exif_gps_fails(self):
        ex = Image.Exif()
        ex[0x8825] = {1: "N", 2: (40.0, 6.0, 0.0)}
        errs, _ = images.check_image_bytes(jpeg_bytes(exif=ex))
        self.assertTrue(any("GPS" in e for e in errs))

    def test_xmp_gps_fails(self):
        xmp = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
               b'<rdf:Description xmlns:exif="http://ns.adobe.com/exif/1.0/" exif:GPSLatitude="40,6.0N"/></rdf:RDF></x:xmpmeta>')
        errs, _ = images.check_image_bytes(jpeg_bytes(xmp=xmp))
        self.assertTrue(any("GPS" in e for e in errs))


class NpzTests(unittest.TestCase):
    def test_deterministic_npz_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as d:
            arrays = dict(image_id=np.array(["a", "b"]), logits=np.ones((2, 3), np.float32))
            common.save_npz(Path(d) / "x.npz", **arrays)
            common.save_npz(Path(d) / "y.npz", **arrays)
            self.assertEqual((Path(d) / "x.npz").read_bytes(), (Path(d) / "y.npz").read_bytes())
            loaded = common.load_npz(Path(d) / "x.npz")
            self.assertEqual(list(loaded["image_id"]), ["a", "b"])

    def test_object_arrays_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "o.npz", image_id=np.array(["a", None], dtype=object))
            with self.assertRaises(ValueError):
                common.load_npz(Path(d) / "o.npz")


class ContractSpecTests(unittest.TestCase):
    def test_contract_column_lists_have_the_frozen_widths(self):
        self.assertEqual(len(common.contract_columns("c1_predictions", "predictions.csv")), 18)
        self.assertEqual(len(common.contract_columns("c2_reliability_scores", "reliability_scores.csv")), 10)
        self.assertEqual(len(common.contract_columns("c3_team_images", "team_images.csv")), 14)

    def test_contract_files_are_valid_json_with_lf(self):
        for p in sorted((REPO / "contracts").glob("*.json")):
            raw = p.read_bytes()
            self.assertNotIn(b"\r", raw, p.name)
            json.loads(raw.decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
