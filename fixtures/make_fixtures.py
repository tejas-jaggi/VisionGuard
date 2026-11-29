"""Deterministic synthetic fixture generator for the interface gate (tests/interface_gate.json).

Usage:  python fixtures/make_fixtures.py [--out DIR]
Default DIR: $VG_DATA_ROOT/fixtures/interface_gate. DIR must not exist yet and must be outside this
repository. Every run with the same code produces byte-identical files.

One self-contained folder is written per executable gate case (55 cases; R-1 needs no files):
  <case>/config_root/configs/...   fixture-only category lists, provisional-value configs, approval records
  <case>/data_root/outputs/...     synthetic contract files (CSV, NPZ, JSON) and generated JPEGs
  <case>/invoke.json               which validator to run and its arguments (paths relative to <case>)
plus fixtures_index.json (each case's base case and the files that differ from it).
Only synthetic data is generated: no real photos, dataset images or personal data."""
import argparse
import copy
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from foundation import common as cm                    # noqa: E402

C1_COLS = cm.contract_columns("c1_predictions", "predictions.csv")
C2_COLS = cm.contract_columns("c2_reliability_scores", "reliability_scores.csv")
C3_COLS = cm.contract_columns("c3_team_images", "team_images.csv")

CLF, INF, REL, EVAL, COL = ("clf-20261201-100000-c001", "inf-20261201-110000-a001", "rel-20261201-120000-b001",
                            "eval-20261201-130000-e001", "col-20261201-090000-d001")
CKPT_PATH = f"outputs/classifier/{CLF}/checkpoint.pt"
CKPT_SHA = hashlib.sha256(b"synthetic checkpoint bytes v1").hexdigest()
LISTS = {"FX4-a": [("Banana", 6), ("Granny-Smith", 1), ("Yellow-Onion", 68), ("Lemon", 8)],
         "FX3-b": [("Granny-Smith", 1), ("Yellow-Onion", 68), ("Lemon", 8)],
         "FX4-c": [("Banana", 6), ("Granny-Smith", 1), ("Yellow-Onion", 68), ("Lime", 9)]}
COLLECTION_CFG = {"status": "fixture-only values", "condition_codes": ["PLN", "CLT", "HND", "BAG"], "unfamiliar_codes": ["ZZAA"]}
RELIABILITY_CFG = {"status": "fixture-only values", "reliability_train_sources": ["none", "gsd_test", "crossfit_gsd_train"],
                   "pending_ta_sources": ["gsd_test"]}
GSD_ROWS = [("train/Fruit/Lemon/Lemon_001.jpg", "gsd_train", "Lemon", "true"),
            ("val/Fruit/Apple/Granny-Smith/Granny-Smith_002.jpg", "gsd_val", "Granny-Smith", "false"),
            ("test/Vegetables/Onion/Yellow-Onion/Yellow-Onion_001.jpg", "gsd_test", "Yellow-Onion", "false"),
            ("test/Fruit/Kiwi/Kiwi_001.jpg", "gsd_test", "Kiwi", "false")]
TEAM_ITEMS = [("C-K-BANA-01", "Banana", "team_dev", ("PLN", "CLT"), "FX4-a"),
              ("C-K-GRSM-01", "Granny-Smith", "team_final", ("PLN", "HND"), "FX4-a"),
              ("C-K-YONI-01", "Yellow-Onion", "team_final", ("BAG", "CLT"), "FX4-a"),
              ("C-U-ZZAA-01", "UNF:ZZAA", "team_final", ("PLN", "BAG"), "FX4-a")]
TIMES = ("2026-12-01T10:00:00Z", "2026-12-01T10:00:05Z")


# --- byte helpers --------------------------------------------------------------------------------
def csv_bytes(cols, rows):
    buf = io.StringIO(newline="")
    import csv
    w = csv.DictWriter(buf, cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def npz_bytes(**arrays):
    buf = io.BytesIO()
    cm.save_npz(buf, **arrays)
    return buf.getvalue()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def jpeg(seed, exif=None):
    rng = np.random.default_rng(1000 + seed)
    im = Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90, **({"exif": exif} if exif is not None else {}))
    return buf.getvalue()


def config_files():
    files = {f"config_root/configs/categories/{lid}.csv": csv_bytes(["class_name", "gsd_class_id"],
             [{"class_name": n, "gsd_class_id": str(i)} for n, i in rows]) for lid, rows in LISTS.items()}
    files["config_root/configs/collection/allowed_values.json"] = json_bytes(COLLECTION_CFG)
    files["config_root/configs/reliability/allowed_values.json"] = json_bytes(RELIABILITY_CFG)
    return files


def manifest_base(stage, run_id, outputs, inputs=(), **extra):
    cfg = {"fixture": True, "stage": stage}
    m = {"run_id": run_id, "stage": stage, "git_commit": "fixture", "git_dirty": False,
         "config_path": f"configs/{stage}/fixture.json", "config_sha256": sha(json_bytes(cfg)), "config": cfg,
         "seeds": {"numpy": 0}}
    m.update(extra)
    m.update({"versions": {"python": "fixture"}, "device": "cpu", "inputs": list(inputs),
              "outputs": outputs, "started_at": TIMES[0], "finished_at": TIMES[1], "status": "ok"})
    return m


def kind(label, list_id):
    return "known" if label in [n for n, _ in LISTS[list_id]] else "unfamiliar"


# --- contract 1 ------------------------------------------------------------------------------------
def c1_state(list_id="FX4-a", items=TEAM_ITEMS, records=None):
    names = [n for n, _ in LISTS[list_id]]
    rng = np.random.default_rng(7)
    rows, logits = [], []
    for img, split, label, train in GSD_ROWS:
        rows.append(dict(source="gsd", image_id=img, split=split, true_label=label, in_classifier_training=train,
                         physical_item_id="", category_list_id_at_collection="", label_kind_at_collection="", condition=""))
    for item, label, split, conds, coll in items:
        for c in conds:
            rows.append(dict(source="team", image_id=f"{item}_{c}_1", split=split, true_label=label,
                             in_classifier_training="false", physical_item_id=item, category_list_id_at_collection=coll,
                             label_kind_at_collection=kind(label, coll), condition=c))
    for r in rows:
        z = rng.normal(0.0, 1.0, len(names)).astype(np.float32)
        if r["true_label"] in names:
            z[names.index(r["true_label"])] += np.float32(3.0)
        logits.append(z)
        r.update(inference_run_id=INF, classifier_run_id=CLF, category_list_id=list_id,
                 label_kind=kind(r["true_label"], list_id), pred_label=names[int(np.argmax(z))],
                 top1_prob=repr(cm.softmax_max(z)), fold="", preprocess_id="fx-preprocess-v1", checkpoint_sha256=CKPT_SHA)
    logits = np.stack(logits).astype(np.float32)
    feats = np.random.default_rng(11).normal(0.0, 1.0, (len(rows), 512)).astype(np.float32)
    return {"list_id": list_id, "rows": rows, "ids": [r["image_id"] for r in rows], "logits": logits,
            "features": feats, "records": records or {}, "manifest_extra": {}}


def c1_files(st):
    run = f"data_root/outputs/inference/{INF}"
    files = config_files()
    files[f"{run}/predictions.csv"] = csv_bytes(C1_COLS, st["rows"])
    files[f"{run}/arrays.npz"] = npz_bytes(image_id=np.array(st["ids"]), logits=st["logits"], features=st["features"])
    approvals = []
    for frm, ids in sorted(st["records"].items()):
        rel = f"configs/approvals/label_kind_changes_{frm}_to_{st['list_id']}.csv"
        b = csv_bytes(["image_id", "approved_by", "approved_date"],
                      [{"image_id": i, "approved_by": "AB", "approved_date": "2026-11-28"} for i in ids])
        files[f"config_root/{rel}"] = b
        approvals.append({"path": rel, "sha256": sha(b)})
    outputs = [{"path": p.removeprefix("data_root/"), "sha256": sha(files[p])}
               for p in (f"{run}/predictions.csv", f"{run}/arrays.npz")]
    extra = dict(category_list_id=st["list_id"], classifier_run_id=CLF, upstream_run_ids=[CLF],
                 inputs=[{"path": CKPT_PATH, "sha256": CKPT_SHA}])
    if approvals:
        extra["label_kind_approvals"] = approvals
    extra.update(st["manifest_extra"])
    files[f"{run}/run_manifest.json"] = json_bytes(manifest_base("inference", INF, outputs, **extra))
    return files, {"validator": "C1", "args": [run, "--config-root", "config_root"]}


def team_ids(st, item):
    return [r["image_id"] for r in st["rows"] if r["physical_item_id"] == item]


def row_of(st, image_id):
    return next(r for r in st["rows"] if r["image_id"] == image_id)


APPROVAL2_ITEMS = TEAM_ITEMS + [("C-K-BANA-02", "Banana", "team_final", ("HND", "BAG"), "FX4-c")]


def c1_approval1():
    st = c1_state("FX3-b")
    st["records"] = {"FX4-a": team_ids(st, "C-K-BANA-01")}
    return st


def c1_approval2():
    st = c1_state("FX3-b", APPROVAL2_ITEMS)
    st["records"] = {"FX4-a": team_ids(st, "C-K-BANA-01"), "FX4-c": team_ids(st, "C-K-BANA-02")}
    return st


def _top1_shift(st):
    r = row_of(st, "C-K-GRSM-01_PLN_1")
    v = float(r["top1_prob"])
    r["top1_prob"] = repr(round(v - 0.05 if v > 0.1 else v + 0.05, 6))


def _swap_approved_id(st):
    """Replace one changed (Banana) row in the approval record with a row whose kind did not change."""
    st["records"]["FX4-a"] = [team_ids(st, "C-K-BANA-01")[0], "C-K-GRSM-01_PLN_1"]


def _drop_npz_id(st):
    i = st["ids"].index("test/Fruit/Kiwi/Kiwi_001.jpg")
    st["ids"].pop(i)
    st["logits"] = np.delete(st["logits"], i, axis=0)
    st["features"] = np.delete(st["features"], i, axis=0)


C1_FAULTS = {
    "G1-1": ("C1-CLEAN", lambda st: st["rows"].append(copy.deepcopy(st["rows"][0]))),
    "G1-2": ("C1-CLEAN", lambda st: st["rows"][1].update(classifier_run_id="clf-20261201-100000-c002")),
    "G1-3": ("C1-CLEAN", lambda st: row_of(st, "C-K-BANA-01_PLN_1").update(split="pilot")),
    "G1-4": ("C1-CLEAN", lambda st: row_of(st, GSD_ROWS[2][0]).update(in_classifier_training="true")),
    "G1-5": ("C1-CLEAN", lambda st: row_of(st, GSD_ROWS[1][0]).update(label_kind="unfamiliar")),
    "G1-6": ("C1-CLEAN", lambda st: row_of(st, "C-K-YONI-01_BAG_1").update(pred_label="Mango")),
    "G1-7": ("C1-CLEAN", _top1_shift),
    "G1-8": ("C1-CLEAN", lambda st: st.update(logits=np.hstack([st["logits"], np.zeros((len(st["ids"]), 1), np.float32)]))),
    "G1-9": ("C1-CLEAN", _drop_npz_id),
    "G1-10": ("C1-CLEAN", lambda st: row_of(st, "C-K-GRSM-01_HND_1").update(split="team_dev")),
    "G1-11": ("C1-CLEAN", lambda st: row_of(st, "C-K-YONI-01_BAG_1").update(label_kind_at_collection="unfamiliar")),
    "G1-12": ("C1-APPROVAL-1", lambda st: st.update(records={})),
    "G1-13": ("C1-APPROVAL-1", lambda st: _swap_approved_id(st)),
    "G1-14": ("C1-APPROVAL-2", lambda st: st["records"].pop("FX4-c")),
    "G1-15": ("C1-CLEAN", lambda st: st["rows"][2].update(inference_run_id="inf-20261201-110000-a002")),
    "G1-16": ("C1-CLEAN", lambda st: st["rows"][3].update(checkpoint_sha256=sha(b"another checkpoint"))),
    "G1-17": ("C1-CLEAN", lambda st: [r.update(classifier_run_id="clf-20261201-100000-c003") for r in st["rows"]]),
}


# --- contract 2 ------------------------------------------------------------------------------------
def c2_state(pending=False):
    c1 = c1_state()
    rng = np.random.default_rng(23)
    trained = "gsd_test" if pending else "crossfit_gsd_train"
    rows = []
    for r in c1["rows"]:
        if r["source"] == "team":
            for method, cfg, src in (("baseline", "baseline-fx-v1", "none"), ("lr", "lr-fx-v1", trained), ("mlp", "mlp-fx-v1", trained)):
                score = r["top1_prob"] if method == "baseline" else repr(round(float(rng.uniform()), 6))
                rows.append(dict(reliability_run_id=REL, inference_run_id=INF, classifier_run_id=CLF, image_id=r["image_id"],
                                 split=r["split"], method=method, method_config_id=cfg, reliability_train_source=src,
                                 score=score, diagnostic="false"))
    for r in c1["rows"]:
        if r["source"] == "gsd":
            rows.append(dict(reliability_run_id=REL, inference_run_id=INF, classifier_run_id=CLF, image_id=r["image_id"],
                             split=r["split"], method="lr", method_config_id="lr-fx-v1", reliability_train_source=trained,
                             score=repr(round(float(rng.uniform()), 6)), diagnostic="true"))
    return {"c1": c1, "rows": rows, "manifest_extra": {}}


def c2_files(st):
    files, _ = c1_files(st["c1"])
    run = f"data_root/outputs/reliability/{REL}"
    files[f"{run}/reliability_scores.csv"] = csv_bytes(C2_COLS, st["rows"])
    c1p = f"data_root/outputs/inference/{INF}/predictions.csv"
    extra = dict(training_inference_run_ids=[], scored_inference_run_id=INF, upstream_run_ids=[INF],
                 inputs=[{"path": c1p.removeprefix("data_root/"), "sha256": sha(files[c1p])}])
    extra.update(st["manifest_extra"])
    outputs = [{"path": f"outputs/reliability/{REL}/reliability_scores.csv", "sha256": sha(files[f"{run}/reliability_scores.csv"])}]
    files[f"{run}/run_manifest.json"] = json_bytes(manifest_base("reliability", REL, outputs, **extra))
    return files, {"validator": "C2", "args": [run, "--data-root", "data_root", "--config-root", "config_root"]}


def c2_row(st, image_id, method):
    return next(r for r in st["rows"] if r["image_id"] == image_id and r["method"] == method)


def _c2_extra_row(st):
    r = copy.deepcopy(c2_row(st, "C-K-BANA-01_PLN_1", "lr"))
    r.update(image_id="C-K-BANA-01_HND_9")
    st["rows"].append(r)


def _c2_baseline_shift(st):
    r = c2_row(st, "C-K-GRSM-01_PLN_1", "baseline")
    v = float(r["score"])
    r["score"] = repr(round(v - 0.01 if v > 0.5 else v + 0.01, 6))


C2_FAULTS = {
    "G2-1.a": ("C2-CLEAN", lambda st: c2_row(st, "C-K-BANA-01_PLN_1", "lr").update(score="1.2")),
    "G2-1.b": ("C2-CLEAN", lambda st: c2_row(st, "C-K-GRSM-01_HND_1", "lr").update(score="")),
    "G2-2": ("C2-CLEAN", lambda st: st["rows"].append(copy.deepcopy(c2_row(st, "C-K-YONI-01_CLT_1", "mlp")))),
    "G2-3": ("C2-CLEAN", _c2_extra_row),
    "G2-4": ("C2-CLEAN", lambda st: [r.update(classifier_run_id="clf-20261201-100000-c003") for r in st["rows"]]),
    "G2-5": ("C2-CLEAN", lambda st: [r.update(inference_run_id="inf-20261201-110000-a002") for r in st["rows"] if r["method"] == "mlp"]),
    "G2-6": ("C2-CLEAN", lambda st: st["rows"].remove(c2_row(st, "C-U-ZZAA-01_BAG_1", "mlp"))),
    "G2-7": ("C2-CLEAN", _c2_baseline_shift),
    "G2-8": ("C2-CLEAN", lambda st: c2_row(st, "C-K-YONI-01_BAG_1", "baseline").update(reliability_train_source="crossfit_gsd_train")),
    "G2-9": ("C2-CLEAN", lambda st: c2_row(st, GSD_ROWS[3][0], "lr").update(diagnostic="false")),
    "G2-10": ("C2-CLEAN", lambda st: c2_row(st, "C-K-BANA-01_CLT_1", "lr").update(reliability_train_source="none")),
}


# --- contract 3 ------------------------------------------------------------------------------------
C3_ITEMS = [("C-K-BANA-01", "Banana", "team_dev", ("PLN", "CLT"), "FX4-a", ("AB", "CD")),
            ("C-K-GRSM-01", "Granny-Smith", "team_final", ("PLN", "HND"), "FX4-a", ("EF", "GH")),
            ("C-K-YONI-01", "Yellow-Onion", "team_final", ("BAG", "CLT"), "FX4-c", ("AB", "EF")),
            ("C-U-ZZAA-01", "UNF:ZZAA", "team_final", ("PLN", "BAG"), "FX4-a", ("CD", "AB"))]


def c3_state():
    rows, images, n = [], {}, 0
    for item, label, split, conds, coll, (who, ver) in C3_ITEMS:
        for c in conds:
            n += 1
            img = f"{item}_{c}_1"
            path = f"team_photos/images/{img}.jpg"
            images[path] = jpeg(n)
            rows.append(dict(col_run_id=COL, image_id=img, physical_item_id=item, split=split, true_label=label,
                             category_list_id_at_collection=coll, label_kind_at_collection=kind(label, coll), condition=c,
                             relative_path=path, sha256=None, label_source="PLU sticker" if n % 2 else "shelf tag",
                             collector=who, verifier=ver, captured_date="" if n == 3 else "2026-12-02"))
    return {"rows": rows, "images": images}


def c3_files(st):
    files = config_files()
    for path, b in st["images"].items():
        files[f"data_root/{path}"] = b
    rows = [dict(r, sha256=r["sha256"] if r["sha256"] is not None else sha(st["images"][r["relative_path"]])) for r in st["rows"]]
    csv_path = f"data_root/outputs/collection_export/{COL}/team_images.csv"
    files[csv_path] = csv_bytes(C3_COLS, rows)
    return files, {"validator": "C3", "args": [csv_path, "--data-root", "data_root", "--config-root", "config_root"]}


def c3_row(st, image_id):
    return next(r for r in st["rows"] if r["image_id"] == image_id)


def _c3_pilot(st):
    r = c3_row(st, "C-K-BANA-01_PLN_1")
    old = r["relative_path"]
    new = "team_photos/images/P-K-BANA-01_PLN_1.jpg"
    st["images"][new] = st["images"].pop(old)
    r.update(image_id="P-K-BANA-01_PLN_1", physical_item_id="P-K-BANA-01", relative_path=new)


def _c3_set_bytes(st, image_id, b):
    st["images"][c3_row(st, image_id)["relative_path"]] = b


def _truncate(st, image_id):
    b = st["images"][c3_row(st, image_id)["relative_path"]]
    _c3_set_bytes(st, image_id, b[: len(b) // 2])


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 80, 40)).save(buf, "PNG")
    return buf.getvalue()


def _gps_jpeg():
    ex = Image.Exif()
    ex[0x8825] = {1: "N", 2: (40.0, 6.0, 0.0), 3: "W", 4: (88.0, 14.0, 0.0)}
    return jpeg(7, exif=ex)


C3_FAULTS = {
    "G3-1": ("C3-CLEAN", _c3_pilot),
    "G3-2": ("C3-CLEAN", lambda st: c3_row(st, "C-K-YONI-01_CLT_1").update(split="team_dev")),
    "G3-3": ("C3-CLEAN", lambda st: c3_row(st, "C-K-GRSM-01_PLN_1").update(verifier="ef")),
    "G3-4": ("C3-CLEAN", lambda st: c3_row(st, "C-K-BANA-01_CLT_1").update(sha256=sha(b"not this file"))),
    "G3-5": ("C3-CLEAN", lambda st: _c3_set_bytes(st, "C-K-GRSM-01_HND_1", st["images"][c3_row(st, "C-K-BANA-01_PLN_1")["relative_path"]])),
    "G3-6.a": ("C3-CLEAN", lambda st: _truncate(st, "C-K-YONI-01_BAG_1")),
    "G3-6.b": ("C3-CLEAN", lambda st: _c3_set_bytes(st, "C-K-YONI-01_BAG_1", _png_bytes())),
    "G3-7": ("C3-CLEAN", lambda st: _c3_set_bytes(st, "C-U-ZZAA-01_PLN_1", _gps_jpeg())),
    "G3-8": ("C3-CLEAN", lambda st: c3_row(st, "C-K-GRSM-01_PLN_1").update(label_kind_at_collection="unfamiliar")),
    "G3-9": ("C3-CLEAN", lambda st: c3_row(st, "C-K-BANA-01_CLT_1").update(category_list_id_at_collection="")),
    "G3-10": ("C3-CLEAN", lambda st: c3_row(st, "C-K-GRSM-01_HND_1").update(split="test")),
    "G3-11": ("C3-CLEAN", lambda st: c3_row(st, "C-U-ZZAA-01_BAG_1").update(category_list_id_at_collection="FX9-none")),
}


# --- contract 4 ------------------------------------------------------------------------------------
C4_STAGES = {"clf": ("classifier", CLF), "inf": ("inference", INF), "rel": ("reliability", REL),
             "eval": ("evaluation", EVAL), "col": ("collection_export", COL)}


def c4_state(code):
    stage, run_id = C4_STAGES[code]
    extra = {"clf": dict(category_list_id="FX4-a", training_set={"splits": ["gsd_train"], "category_list_id": "FX4-a", "fold_file": None}),
             "inf": dict(category_list_id="FX4-a", classifier_run_id=CLF, upstream_run_ids=[CLF],
                         inputs=[{"path": CKPT_PATH, "sha256": CKPT_SHA}]),
             "rel": dict(training_inference_run_ids=[], scored_inference_run_id=INF, upstream_run_ids=[INF]),
             "eval": dict(upstream_run_ids=[REL, INF]),
             "col": dict(category_list_id="FX4-a")}[code]
    return {"stage": stage, "run_id": run_id, "extra": extra, "remove": [], "output_override": {}}


def c4_files(st):
    files = config_files()
    run = f"outputs/{st['stage']}/{st['run_id']}"
    out_rel = f"{run}/{st['stage']}_output.txt"
    content = f"synthetic {st['stage']} output\n".encode("utf-8")
    files[f"data_root/{out_rel}"] = content
    output = {"path": out_rel, "sha256": sha(content)}
    output.update(st["output_override"])
    m = manifest_base(st["stage"], st["run_id"], [output], **copy.deepcopy(st["extra"]))
    for k in st["remove"]:
        m.pop(k, None)
    files[f"data_root/{run}/run_manifest.json"] = json_bytes(m)
    return files, {"validator": "C4", "args": [f"data_root/{run}/run_manifest.json", "--data-root", "data_root"]}


C4_FAULTS = {
    "G4-1": ("C4-CLEAN.rel", lambda st: st.update(run_id="inf-20261201-120000-b001")),
    "G4-2": ("C4-CLEAN.rel", lambda st: st["remove"].append("scored_inference_run_id")),
    "G4-3": ("C4-CLEAN.rel", lambda st: st["output_override"].update(path="C:/fixture/abs/reliability_output.txt")),
    "G4-4": ("C4-CLEAN.rel", lambda st: st["output_override"].update(sha256=sha(b"tampered output"))),
}


# --- assembly ----------------------------------------------------------------------------------------
def build_all():
    bases = {"C1-CLEAN": (c1_state, c1_files), "C1-APPROVAL-1": (c1_approval1, c1_files), "C1-APPROVAL-2": (c1_approval2, c1_files),
             "C2-CLEAN": (c2_state, c2_files), "C2-PENDING-TA": (lambda: c2_state(pending=True), c2_files),
             "C3-CLEAN": (c3_state, c3_files)}
    bases.update({f"C4-CLEAN.{code}": ((lambda code=code: c4_state(code)), c4_files) for code in C4_STAGES})
    cases = {}
    for cid, (make, render) in bases.items():
        files, invoke = render(make())
        cases[cid] = {"files": files, "invoke": invoke, "base": None}
    for faults, render in ((C1_FAULTS, c1_files), (C2_FAULTS, c2_files), (C3_FAULTS, c3_files), (C4_FAULTS, c4_files)):
        for cid, (base, mutate) in faults.items():
            make = bases[base][0]
            st = make()
            mutate(st)
            files, invoke = render(st)
            cases[cid] = {"files": files, "invoke": invoke, "base": base}
    return cases


def expected_case_ids():
    spec = json.loads((REPO / "tests" / "interface_gate.json").read_text(encoding="utf-8"))
    return {c["id"] for e in spec["entries"] if e["kind"] != "repo_ignore" for c in (e.get("cases") or [e])}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate the synthetic interface-gate fixtures.")
    ap.add_argument("--out", help="output folder (default: $VG_DATA_ROOT/fixtures/interface_gate)")
    a = ap.parse_args(argv)
    if a.out is None:
        if not os.environ.get("VG_DATA_ROOT"):
            print("ERROR: give --out or set VG_DATA_ROOT")
            return 1
        a.out = str(Path(os.environ["VG_DATA_ROOT"]) / "fixtures" / "interface_gate")
    out = Path(a.out).resolve()
    if out == REPO or out.is_relative_to(REPO):
        print(f"ERROR: {out} is inside the repository; fixtures must live under VG_DATA_ROOT outside it")
        return 1
    if out.exists():
        print(f"ERROR: {out} already exists; choose a new folder (fixture folders are write-once)")
        return 1
    cases = build_all()
    missing, extra = expected_case_ids() - set(cases), set(cases) - expected_case_ids()
    if missing or extra:
        print(f"ERROR: fixture cases do not match the gate spec: missing {sorted(missing)}, extra {sorted(extra)}")
        return 1
    index = {"generator": "fixtures/make_fixtures.py", "cases": {}}
    for cid in sorted(cases):
        c = cases[cid]
        for rel, b in c["files"].items():
            p = out / cid / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
        (out / cid / "invoke.json").write_bytes(json_bytes(c["invoke"]))
        changed = []
        if c["base"]:
            bf = cases[c["base"]]["files"]
            changed = sorted(k for k in set(bf) | set(c["files"]) if bf.get(k) != c["files"].get(k))
        index["cases"][cid] = {"validator": c["invoke"]["validator"], "base": c["base"], "changed_files": changed}
    (out / "fixtures_index.json").write_bytes(json_bytes(index))
    print(f"wrote {len(cases)} fixture cases to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
