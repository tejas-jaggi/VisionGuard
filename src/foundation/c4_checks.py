"""Contract-4 (run manifest) checks shared by validators/validate_c4.py and the run-manifest helper."""
import datetime as dt
from pathlib import Path

from foundation import common as cm

SPEC = cm.load_contract("c4_run_manifest")
COMMON_REQUIRED = [f["name"] for f in SPEC["fields"] if f.get("required") == "R"]


def _ts_ok(s):
    try:
        dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _entries_ok(v):
    return isinstance(v, list) and all(isinstance(e, dict) and set(e) == {"path", "sha256"}
                                       and isinstance(e["path"], str) and isinstance(e["sha256"], str) for e in v)


def check_manifest(m, data_root, manifest_path=None):
    """Validate a manifest dict; return a Report. Used by the CLI and by the run-manifest helper."""
    rep = cm.Report()
    if not isinstance(m, dict):
        rep.error("C4.json", "run manifest must be a JSON object")
        return rep
    for f in COMMON_REQUIRED:
        if f not in m:
            rep.error("C4.required_field", f"required field {f} is missing")
    stage = m.get("stage")
    if not isinstance(stage, str) or stage not in cm.STAGE_CODES:
        rep.error("C4.stage", f"stage {stage!r} is not one of {sorted(cm.STAGE_CODES)}")
        stage = None
    if "run_id" in m:
        prob = cm.run_id_problem(m["run_id"], stage)
        if prob:
            rep.error("C4.run_id_stage", prob)
    if stage:
        for f in SPEC["fields"]:
            name = f["name"]
            need = (stage in f.get("required_for", [])) or ("required_except" in f and stage not in f["required_except"])
            if need and name not in m:
                rep.error("C4.stage_required", f"stage {stage} requires field {name}")
            allowed_here = f.get("required") == "R" or stage in f.get("required_for", []) or stage in f.get("optional_for", []) \
                or ("required_except" in f and stage not in f["required_except"])
            if name in m and not allowed_here:
                rep.error("C4.stage_field_not_allowed", f"field {name} is not used by stage {stage}")

    types = {"git_dirty": lambda v: isinstance(v, bool), "config": lambda v: isinstance(v, dict),
             "seeds": lambda v: isinstance(v, dict), "versions": lambda v: isinstance(v, dict),
             "device": lambda v: v in ("cpu", "cuda"), "status": lambda v: v in ("ok", "failed"),
             "git_commit": lambda v: isinstance(v, str) and v != "",
             "config_sha256": lambda v: isinstance(v, str) and bool(cm.SHA256_RE.match(v)),
             "started_at": _ts_ok, "finished_at": _ts_ok, "inputs": _entries_ok, "outputs": _entries_ok,
             "training_set": lambda v: isinstance(v, dict) and bool(v),
             "category_list_id": lambda v: isinstance(v, str) and v != "",
             "label_kind_approvals": _entries_ok,
             "training_inference_run_ids": lambda v: isinstance(v, list) and all(not cm.run_id_problem(x, "inference") for x in v),
             "upstream_run_ids": lambda v: isinstance(v, list) and all(not cm.run_id_problem(x) for x in v),
             "classifier_run_id": lambda v: not cm.run_id_problem(v, "classifier"),
             "scored_inference_run_id": lambda v: not cm.run_id_problem(v, "inference")}
    for name, ok in types.items():
        if name in m and not ok(m[name]):
            rep.error("C4.field_type", f"field {name} has an invalid value: {m[name]!r}")

    unsafe = set()
    paths = [("config_path", m.get("config_path"))]
    for group in ("inputs", "outputs", "label_kind_approvals"):
        if _entries_ok(m.get(group)):
            paths += [(f"{group}[{i}]", e["path"]) for i, e in enumerate(m[group])]
    for where, p in paths:
        if p is None:
            continue
        prob = cm.path_problem(p)
        if prob:
            rep.error("C4.relative_paths", f"{where}: {prob}")
            if isinstance(p, str):
                unsafe.add(p)

    if _entries_ok(m.get("outputs")):
        for i, e in enumerate(m["outputs"]):
            if e["path"] in unsafe:
                continue
            try:
                fp = cm.resolve_inside(data_root, e["path"])
            except ValueError as ex:
                rep.error("C4.relative_paths", f"outputs[{i}]: {ex}")
                continue
            if not fp.is_file():
                rep.error("C4.output_missing", f"outputs[{i}]: {e['path']} does not exist under the data root")
            elif cm.sha256_file(fp) != e["sha256"]:
                rep.error("C4.output_sha256", f"outputs[{i}]: sha256 does not match {e['path']}")

    if manifest_path is not None and stage and isinstance(m.get("run_id"), str):
        want = (Path(data_root) / "outputs" / stage / m["run_id"] / "run_manifest.json").resolve()
        if Path(manifest_path).resolve() != want:
            rep.error("C4.location", f"run manifest must sit at outputs/{stage}/{m['run_id']}/run_manifest.json under the data root")
    return rep
