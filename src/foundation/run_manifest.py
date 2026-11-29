"""Contract-4 run-manifest helper: every stage script records its run through this module.

Typical use:
    from foundation.run_manifest import Run
    with Run.start("reliability", "configs/reliability/lr.json", data_root=os.environ["VG_DATA_ROOT"],
                   seeds={"numpy": 0}, device="cpu", scored_inference_run_id=inf_id,
                   training_inference_run_ids=[], upstream_run_ids=[inf_id]) as run:
        ... write files into run.dir ...
        run.add_input(f"outputs/inference/{inf_id}/predictions.csv")
        run.add_output("reliability_scores.csv")

Start creates VG_DATA_ROOT/outputs/<stage>/<run_id>/ and refuses to reuse an existing folder (write-once).
Leaving the block writes run_manifest.json once: status "ok", or "failed" if an exception escaped (the
exception is re-raised). The manifest is checked against contract 4 before it is written."""
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import secrets
import subprocess
from pathlib import Path

from foundation import common as cm
from foundation.c4_checks import SPEC, check_manifest

STAGE_FIELDS = {f["name"]: f for f in SPEC["fields"] if f.get("required") != "R"}
VERSION_PACKAGES = ("numpy", "Pillow", "torch", "torchvision", "scikit-learn")


class ManifestError(RuntimeError):
    """The manifest about to be written does not satisfy contract 4."""


def _utc_now():
    return dt.datetime.now(dt.timezone.utc)


def new_run_id(stage, now=_utc_now, rand=lambda: secrets.randbits(16)):
    if stage not in cm.STAGE_CODES:
        raise ValueError(f"unknown stage '{stage}'; expected one of {sorted(cm.STAGE_CODES)}")
    t = now().astimezone(dt.timezone.utc)
    return f"{cm.STAGE_CODES[stage]}-{t:%Y%m%d}-{t:%H%M%S}-{rand() & 0xFFFF:04x}"


def git_info(repo_root):
    """Read-only Git state of the repository: (commit, dirty). Used only when the caller does not inject one."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip())
    return commit, dirty


def _versions():
    v = {"python": platform.python_version()}
    for pkg in VERSION_PACKAGES:
        try:
            v[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            v[pkg] = None
    return v


def _iso(t):
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Run:
    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.inputs, self.outputs, self.finished = [], [], False

    @classmethod
    def start(cls, stage, config_path, *, data_root, seeds, device, repo_root=cm.REPO_ROOT,
              git_info=git_info, now=_utc_now, rand=lambda: secrets.randbits(16), run_id=None, **stage_fields):
        if stage not in cm.STAGE_CODES:
            raise ValueError(f"unknown stage '{stage}'; expected one of {sorted(cm.STAGE_CODES)}")
        repo_root, data_root = Path(repo_root).resolve(), Path(data_root).resolve()
        if data_root == repo_root or data_root.is_relative_to(repo_root):
            raise ValueError(f"data root {data_root} is inside the repository; VG_DATA_ROOT must be outside it")
        if not data_root.is_dir():
            raise ValueError(f"data root {data_root} does not exist")
        prob = cm.path_problem(config_path)
        if prob or not config_path.startswith("configs/") or not config_path.endswith(".json"):
            raise ValueError(f"config_path must be a relative configs/....json path ({prob or config_path})")
        cfg_file = cm.resolve_inside(repo_root, config_path)
        cfg_bytes = cfg_file.read_bytes()
        config = json.loads(cfg_bytes.decode("utf-8"))
        unknown = sorted(set(stage_fields) - set(STAGE_FIELDS))
        if unknown:
            raise ValueError(f"unknown manifest field(s): {unknown}")
        missing = sorted(n for n, f in STAGE_FIELDS.items()
                         if (stage in f.get("required_for", []) or ("required_except" in f and stage not in f["required_except"]))
                         and n not in stage_fields)
        if missing:
            raise ValueError(f"stage {stage} requires field(s): {missing}")
        run_id = run_id or new_run_id(stage, now, rand)
        prob = cm.run_id_problem(run_id, stage)
        if prob:
            raise ValueError(prob)
        try:
            commit, dirty = git_info(repo_root)
        except (OSError, subprocess.CalledProcessError):
            commit, dirty = "none", True
        run_dir = data_root / "outputs" / stage / run_id
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(exist_ok=False)                     # write-once: an existing run folder is never reused
        return cls(stage=stage, run_id=run_id, dir=run_dir, data_root=data_root, repo_root=repo_root, now=now,
                   started=now(), base={"run_id": run_id, "stage": stage, "git_commit": commit, "git_dirty": bool(dirty),
                                        "config_path": config_path, "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
                                        "config": config, "seeds": dict(seeds), **stage_fields,
                                        "versions": _versions(), "device": device})

    def _entry(self, rel):
        prob = cm.path_problem(rel)
        if prob:
            raise ValueError(prob)
        fp = cm.resolve_inside(self.data_root, rel)
        if not fp.is_file():
            raise FileNotFoundError(f"{rel} does not exist under the data root")
        return {"path": rel, "sha256": cm.sha256_file(fp)}

    def add_input(self, rel_path):
        """Record a file read by the run (path relative to VG_DATA_ROOT)."""
        self.inputs.append(self._entry(rel_path))

    def add_output(self, name):
        """Record a file written into this run's folder (name relative to the run folder)."""
        prob = cm.path_problem(name)
        if prob:
            raise ValueError(prob)
        self.outputs.append(self._entry(f"outputs/{self.stage}/{self.run_id}/{name}"))

    def finish(self, status="ok"):
        if self.finished:
            raise RuntimeError("run manifest already written")
        m = dict(self.base, inputs=self.inputs, outputs=self.outputs, started_at=_iso(self.started),
                 finished_at=_iso(self.now()), status=status)
        path = self.dir / "run_manifest.json"
        rep = check_manifest(m, self.data_root, path)
        if rep.errors:
            m["status"] = "failed"
        cm.write_json(path, m, exclusive=True)          # write-once: never replaces an existing manifest
        self.finished = True
        if rep.errors:
            raise ManifestError("; ".join(f"[{c}] {msg}" for c, msg in rep.errors))
        return path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.finished:
            self.finish("failed" if exc_type else "ok")
        return False
