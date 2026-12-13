"""Synthetic fixtures for the classifier tests (not a test module).

A tiny GroceryStoreDataset-shaped ZIP (same index format and folder layout) whose images are small generated
JPEGs: one flat colour per class plus noise. No real dataset image, photo or model is used. Everything is
written under a temporary folder supplied by the test."""
import io
import json
import random
import zipfile
from pathlib import Path

from PIL import Image

HEADER = ("Class Name (str),Class ID (int),Coarse Class Name (str),Coarse Class ID (int),"
          "Iconic Image Path (str),Product Description Path (str)")
# name, class id, coarse name, coarse id, folder under the split, colour
CLASSES = [("Golden-Delicious", 0, "Apple", 0, "Fruit/Apple/Golden-Delicious", (220, 200, 60)),
           ("Banana", 6, "Banana", 3, "Fruit/Banana", (250, 230, 30)),
           ("Kiwi", 7, "Kiwi", 4, "Fruit/Kiwi", (90, 140, 40)),
           ("Arla-Standard-Milk", 50, "Milk", 30, "Packages/Milk/Arla-Standard-Milk", (240, 240, 250))]
COUNTS = {"train": {"Golden-Delicious": 4, "Banana": 4, "Kiwi": 4, "Arla-Standard-Milk": 2},
          "val": {"Golden-Delicious": 2, "Banana": 2, "Arla-Standard-Milk": 1},
          "test": {"Golden-Delicious": 2, "Banana": 2, "Kiwi": 2, "Arla-Standard-Milk": 1}}
LIST_ID = "FXA-a"
LIST_ROWS = [("Golden-Delicious", 0), ("Banana", 6), ("Kiwi", 7)]
GSD_REL = "datasets/gsd_synthetic.zip"


def jpeg(colour, seed, size=40):
    rnd = random.Random(seed)
    img = Image.new("RGB", (size, size), colour)
    px = img.load()
    for _ in range(size * 4):
        x, y = rnd.randrange(size), rnd.randrange(size)
        px[x, y] = tuple(max(0, min(255, c + rnd.randint(-40, 40))) for c in colour)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def index_lines(split):
    out = []
    for name, cid, _, coarse, folder, _ in CLASSES:
        out += [f"{split}/{folder}/{name}_{i:03d}.jpg, {cid}, {coarse}" for i in range(1, COUNTS[split].get(name, 0) + 1)]
    return out


def make_gsd_zip(path, real_images=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    colours = {c[0]: c[5] for c in CLASSES}
    with zipfile.ZipFile(path, "w") as z:
        pre = "GroceryStoreDataset-master/dataset/"
        z.writestr(pre + "classes.csv", "\r\n".join(
            [HEADER] + [f"{n},{cid},{cn},{cc},/iconic/{n}.jpg,/iconic/{n}.txt" for n, cid, cn, cc, _, _ in CLASSES]) + "\r\n")
        for k, split in enumerate(COUNTS):
            lines = index_lines(split)
            z.writestr(pre + f"{split}.txt", "\n".join(lines) + "\n")
            for j, line in enumerate(lines):
                rel = line.split(",")[0]
                name = rel.split("/")[-2]
                z.writestr(pre + rel, jpeg(colours[name], seed=k * 1000 + j) if real_images else b"placeholder")
    return path


def make_roots(base, real_images=True):
    """Create <base>/repo (config root) and <base>/data (VG_DATA_ROOT with the synthetic ZIP)."""
    base = Path(base)
    repo, data = base / "repo", base / "data"
    files = {"configs/categories/FXA-a.csv": "class_name,gsd_class_id\n" + "".join(f"{n},{i}\n" for n, i in LIST_ROWS),
             "configs/collection/allowed_values.json": json.dumps(
                 {"status": "test-only values", "condition_codes": ["PLN"], "unfamiliar_codes": []})}
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(text.encode("utf-8"))
    data.mkdir(parents=True, exist_ok=True)
    make_gsd_zip(data / GSD_REL, real_images)
    return repo, data


DROP = object()                                         # config(key=DROP) removes the key; None sets JSON null


def preprocess(**changes):
    """A complete synthetic preprocess block (test placeholders, not the PV-8 decision)."""
    pre = {"preprocess_id": "synthetic-test-v1", "exif_transpose": False,
           "resize": {"shorter_side": 32, "interpolation": "bilinear"}, "crop": {"center": 32},
           "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}, "train_augment": []}
    for key, value in changes.items():
        if value is DROP:
            pre.pop(key, None)
        else:
            pre[key] = value
    return pre


def config(**changes):
    """A complete synthetic config. All provisional values here are test placeholders, not project decisions."""
    cfg = {"category_list_id": LIST_ID,
           "dataset": {"gsd_path": GSD_REL},
           "training": {"splits": ["gsd_train"], "fold": None},
           "selection": {"splits": ["gsd_val"], "purposes": ["checkpoint_selection"],
                         "checkpoint_rule": "best_selection_accuracy"},
           "model": {"architecture": "resnet18", "initial_weights": {"source": "none"}, "fine_tune": "full"},
           "preprocess": preprocess(),
           "optimizer": {"name": "sgd", "lr": 0.01, "momentum": 0.9, "weight_decay": 0.0},
           "epochs": 2, "batch_size": 4, "seed": 0, "device": "cpu", "num_workers": 0, "deterministic": True}
    for key, value in changes.items():
        if value is DROP:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    return cfg


def write_config(repo, cfg, name="synthetic.json"):
    rel = f"configs/classifier/{name}"
    (Path(repo) / rel).parent.mkdir(parents=True, exist_ok=True)
    (Path(repo) / rel).write_bytes((json.dumps(cfg, indent=2) + "\n").encode("utf-8"))
    return rel
