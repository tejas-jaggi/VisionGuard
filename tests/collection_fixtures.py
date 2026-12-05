"""Synthetic test material for the collection tooling tests (manifest validator and exporter).

Everything is generated into a temporary folder: generated noise JPEGs, a fixture-only category list,
a fixture-only collection config (unfamiliar codes ZZAA, grocery, and ZZOD, out-of-domain) and a manifest. No real photos, dataset images
or personal data; initials are fictional."""
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SPEC = json.loads((REPO / "configs" / "collection" / "manifest_spec.json").read_text(encoding="utf-8"))
COLS = [c["name"] for c in SPEC["columns"]]
LIST_ID = "FX4-a"
LISTS = {"FX4-a": [("Banana", 6), ("Granny-Smith", 1), ("Yellow-Onion", 68), ("Lemon", 8)],
         "FX4-c": [("Banana", 6), ("Granny-Smith", 1), ("Yellow-Onion", 68), ("Lime", 9)]}
COLLECTION_CFG = {"status": "fixture-only values", "condition_codes": ["PLN", "CLT", "HND", "BAG"],
                  "unfamiliar_codes": ["ZZAA", "ZZOD"], "unfamiliar_codes_grocery": ["ZZAA"],
                  "unfamiliar_codes_out_of_domain": ["ZZOD"],
                  "known_item_codes": {"BANA": "Banana", "GRSM": "Granny-Smith", "YONI": "Yellow-Onion",
                                       "LEMO": "Lemon", "LIME": "Lime"}}
IMAGES_DIR = "team_photos/images"
GIT = lambda root: ("0123456789abcdef0123456789abcdef01234567", False)

# (item_id, kind, gsd_class, unfamiliar_type, role, conditions, collector, verifier)
ITEMS = [("C-K-BANA-01", "K", "Banana", "", "team_dev", ("PLN", "CLT"), "AB", "CD"),
         ("C-K-GRSM-01", "K", "Granny-Smith", "", "team_final", ("PLN", "HND"), "EF", "AB"),
         ("C-K-YONI-01", "K", "Yellow-Onion", "", "team_final", ("BAG", "CLT"), "CD", "EF"),
         ("C-U-ZZAA-01", "U", "", "ZZAA", "team_final", ("PLN", "BAG"), "AB", "EF")]


def jpeg_bytes(seed, exif=None):
    rng = np.random.default_rng(5000 + seed)
    im = Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90, **({"exif": exif} if exif is not None else {}))
    return buf.getvalue()


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 80, 40)).save(buf, "PNG")
    return buf.getvalue()


def gps_jpeg_bytes():
    ex = Image.Exif()
    ex[0x8825] = {1: "N", 2: (40.0, 6.0, 0.0), 3: "W", 4: (88.0, 14.0, 0.0)}
    return jpeg_bytes(99, exif=ex)


def clean_rows():
    """Manifest rows: per item one ID-card photo and two usable item photos; one extra rejected take."""
    rows, n = [], 0
    for item, kind, gsd, unf, role, conds, who, ver in ITEMS:
        base = dict(item_id=item, phase="C", kind=kind, gsd_class=gsd, unfamiliar_type=unf, role=role,
                    collector=who, category_list_id_at_collection=LIST_ID, captured_date="2026-12-02",
                    setting="table", device="phone1", notes="", reject_reason="", sha256="")
        rows.append(dict(base, photo_id=f"{item}_IDC_1", capture_type="idcard", condition="IDC", take="1", usable="yes",
                         verifier="", label_verified="", label_source="", original_filename=f"IMG_{n:04d}.jpg"))
        n += 1
        for c in conds:
            rows.append(dict(base, photo_id=f"{item}_{c}_1", capture_type="photo", condition=c, take="1", usable="yes",
                             verifier=ver, label_verified="yes", label_source="PLU sticker" if kind == "K" else "visual",
                             original_filename=f"IMG_{n:04d}.jpg"))
            n += 1
    banana = rows[0]
    rows.append(dict(banana, photo_id="C-K-BANA-01_PLN_2", capture_type="photo", condition="PLN", take="2", usable="no",
                     reject_reason="blurry", verifier="", label_verified="", label_source="", original_filename="IMG_0099.jpg"))
    return rows


def add_unfamiliar_item(ws, item_id, code, conds=("PLN", "HND"), seed=200):
    """Append a synthetic unfamiliar team_final item (one ID card, two usable photos) to a Workspace."""
    base = dict(item_id=item_id, phase="C", kind="U", gsd_class="", unfamiliar_type=code, role="team_final",
                collector="CD", category_list_id_at_collection=LIST_ID, captured_date="2026-12-02",
                setting="table", device="phone1", notes="", reject_reason="", sha256="")
    new = [dict(base, photo_id=f"{item_id}_IDC_1", capture_type="idcard", condition="IDC", take="1", usable="yes",
                verifier="", label_verified="", label_source="", original_filename="IMG_9000.jpg")]
    for i, c in enumerate(conds):
        new.append(dict(base, photo_id=f"{item_id}_{c}_1", capture_type="photo", condition=c, take="1", usable="yes",
                        verifier="AB", label_verified="yes", label_source="visual",
                        original_filename=f"IMG_90{i + 1:02d}.jpg"))
    for i, r in enumerate(new):
        ws.rows.append(r)
        ws.images[r["photo_id"]] = jpeg_bytes(seed + i)


def truncated(b):
    return b[: len(b) // 2]


def heic_like_bytes():
    """Bytes with an ISO-BMFF 'ftyp heic' header, as an iPhone HEIC renamed to .jpg would have."""
    return b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + bytes(range(256)) * 4


def row(rows, photo_id):
    return next(r for r in rows if r["photo_id"] == photo_id)


class Workspace:
    """A temporary config root (a stand-in repository) and data root, with photos and a manifest."""

    def __init__(self, base, collection_cfg=None):
        self.base = Path(base)
        self.config_root, self.data_root = self.base / "repo", self.base / "data"
        cfg = self.config_root / "configs"
        (cfg / "categories").mkdir(parents=True)
        (cfg / "collection").mkdir(parents=True)
        for lid, items in LISTS.items():
            write_csv(cfg / "categories" / f"{lid}.csv", ["class_name", "gsd_class_id"],
                      [{"class_name": n, "gsd_class_id": str(i)} for n, i in items])
        (cfg / "collection" / "allowed_values.json").write_text(json.dumps(collection_cfg or COLLECTION_CFG),
                                                                encoding="utf-8")
        for name in ("manifest_spec.json", "export-v1.json"):
            shutil.copy(REPO / "configs" / "collection" / name, cfg / "collection" / name)
        (self.data_root / IMAGES_DIR).mkdir(parents=True)
        self.manifest = self.data_root / "team_photos" / "collection_manifest.csv"
        self.rows = clean_rows()
        self.images = {r["photo_id"]: jpeg_bytes(i) for i, r in enumerate(self.rows)}

    def write(self, fill_sha=True):
        """Write photos and the manifest. sha256 is filled from the photo bytes unless a row already has one."""
        for pid, b in self.images.items():
            if b is not None:
                (self.data_root / IMAGES_DIR / f"{pid}.jpg").write_bytes(b)
        rows = []
        for r in self.rows:
            r = dict(r)
            if fill_sha and not r["sha256"] and self.images.get(r["photo_id"]) is not None:
                r["sha256"] = hashlib.sha256(self.images[r["photo_id"]]).hexdigest()
            rows.append(r)
        write_csv(self.manifest, COLS, rows)
        return self.manifest


def write_csv(path, cols, rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    Path(path).write_bytes(buf.getvalue().encode("utf-8"))
