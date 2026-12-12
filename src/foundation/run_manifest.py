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
Before it creates anything, start also checks the manifest's fixed fields against contract 4 (the same check as
the final one, with no outputs recorded yet), so a malformed field is refused before any work starts. Start's
seven explicit refusals (unknown stage, data root inside the repository or missing, config path not under
configs/, unknown or missing stage fields, run id not matching the stage) and that check raise StartRefused, a
ValueError. Other errors keep their own types: for example, a config file that cannot be read or is not JSON.
Leaving the block writes run_manifest.json once: status "ok", or "failed" if an exception escaped (the
exception is re-raised). The manifest is checked against contract 4 before it is written.

If that final check fails, the run is recorded as failed and every recorded output inside the run folder is
deleted (nested files included, emptied sub-folders removed; nothing outside the run folder is touched), so no
apparently usable output survives a run whose manifest is invalid; then ManifestError is raised. An output that
cannot be deleted stays listed in the manifest and is named in the error. If the run body had already raised,
that original exception is the one that propagates; a finalization failure is attached to it as a note.
A manifest that cannot be written raises the OSError itself (not ManifestError)."""
import datetime as dt
import errno
import hashlib
import importlib.metadata
import json
import platform
import secrets
import subprocess
import sys
from pathlib import Path

from foundation import common as cm
from foundation.c4_checks import SPEC, check_manifest

STAGE_FIELDS = {f["name"]: f for f in SPEC["fields"] if f.get("required") != "R"}
VERSION_PACKAGES = ("numpy", "Pillow", "torch", "torchvision", "scikit-learn")


class ManifestError(RuntimeError):
    """The manifest about to be written does not satisfy contract 4."""


class StartRefused(ValueError):
    """Raised by Run.start's explicit refusals and its early contract-4 check, before any folder is created;
    nothing was written. Other errors raised while starting (for example an unreadable config file) keep their
    own types."""


_WINERROR_CANT_RESOLVE_FILENAME = 1921


def _is_link_loop(ex):
    """True only for the RuntimeError that Python 3.12's pathlib raises for a link loop: it raises it while handling
    an OSError with errno ELOOP or Windows error 1921, the same test pathlib itself makes (from Python 3.13 on,
    Path.resolve() no longer raises it). Any other RuntimeError is a programming error and must not be relabelled."""
    ctx = ex.__context__
    return type(ex) is RuntimeError and isinstance(ctx, OSError) and (
        ctx.errno == errno.ELOOP or getattr(ctx, "winerror", None) == _WINERROR_CANT_RESOLVE_FILENAME)


def _note(exc, text):
    """Attach a secondary failure to an exception without replacing it. BaseException.add_note exists from
    Python 3.11; on older versions the text goes to stderr, so this module needs no newer Python than before."""
    add = getattr(exc, "add_note", None)
    if add is not None:
        add(text)
    else:
        print(f"NOTE ({type(exc).__name__}): {text}", file=sys.stderr)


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
            raise StartRefused(f"unknown stage '{stage}'; expected one of {sorted(cm.STAGE_CODES)}")
        repo_root, data_root = Path(repo_root).resolve(), Path(data_root).resolve()
        if data_root == repo_root or data_root.is_relative_to(repo_root):
            raise StartRefused(f"data root {data_root} is inside the repository; VG_DATA_ROOT must be outside it")
        if not data_root.is_dir():
            raise StartRefused(f"data root {data_root} does not exist")
        prob = cm.path_problem(config_path)
        if prob or not config_path.startswith("configs/") or not config_path.endswith(".json"):
            raise StartRefused(f"config_path must be a relative configs/....json path ({prob or config_path})")
        cfg_file = cm.resolve_inside(repo_root, config_path)
        cfg_bytes = cfg_file.read_bytes()
        config = json.loads(cfg_bytes.decode("utf-8"))
        unknown = sorted(set(stage_fields) - set(STAGE_FIELDS))
        if unknown:
            raise StartRefused(f"unknown manifest field(s): {unknown}")
        missing = sorted(n for n, f in STAGE_FIELDS.items()
                         if (stage in f.get("required_for", []) or ("required_except" in f and stage not in f["required_except"]))
                         and n not in stage_fields)
        if missing:
            raise StartRefused(f"stage {stage} requires field(s): {missing}")
        run_id = run_id or new_run_id(stage, now, rand)
        prob = cm.run_id_problem(run_id, stage)
        if prob:
            raise StartRefused(prob)
        try:
            commit, dirty = git_info(repo_root)
        except (OSError, subprocess.CalledProcessError):
            commit, dirty = "none", True
        run_dir = data_root / "outputs" / stage / run_id
        started = now()                                   # one clock reading, as before (started_at)
        base = {"run_id": run_id, "stage": stage, "git_commit": commit, "git_dirty": bool(dirty),
                "config_path": config_path, "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
                "config": config, "seeds": dict(seeds), **stage_fields, "versions": _versions(), "device": device}
        stamp = _iso(started)                             # the final check with no outputs yet: only the fixed fields
        rep = check_manifest(dict(base, inputs=[], outputs=[], started_at=stamp, finished_at=stamp, status="ok"),
                             data_root, run_dir / "run_manifest.json")
        if rep.errors:                                    # refused before any folder exists or any work starts
            raise StartRefused("run manifest would fail contract 4: " + "; ".join(f"[{c}] {m}" for c, m in rep.errors))
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(exist_ok=False)                     # write-once: an existing run folder is never reused
        return cls(stage=stage, run_id=run_id, dir=run_dir, data_root=data_root, repo_root=repo_root, now=now,
                   started=started, base=base)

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

    def _remove_outputs(self):
        """Delete every recorded output of this run; return (entries kept, problems).

        Only files inside this run's folder are deleted: an entry must be outputs/<stage>/<run_id>/<safe relative
        path>, its folder must resolve inside the run folder (no link out of it), and it must not be a folder or
        the manifest. A link is removed itself, never its target. Every entry is attempted even if one fails;
        sub-folders left empty are removed. Entries not deleted are kept, so the manifest stays truthful."""
        run_dir = Path(self.dir).resolve()
        prefix = f"outputs/{self.stage}/{self.run_id}/"
        kept, problems, folders = [], [], set()
        for e in self.outputs:
            p = e.get("path") if isinstance(e, dict) else None
            rel = p[len(prefix):] if isinstance(p, str) and p.startswith(prefix) else None
            if rel is None or cm.path_problem(rel) or rel == "run_manifest.json":
                kept.append(e)
                problems.append(f"{p!r} is not inside this run's folder; not deleted")
                continue
            target = run_dir / rel
            try:
                if not target.parent.resolve().is_relative_to(run_dir):
                    raise ValueError("its folder resolves outside this run's folder")
                if target.is_dir() and not target.is_symlink():
                    raise IsADirectoryError("it is a folder, not a file")
                target.unlink(missing_ok=True)
                folders.update(f for f in target.parents if f != run_dir and f.is_relative_to(run_dir))
            except (OSError, ValueError, RuntimeError) as ex:
                if isinstance(ex, RuntimeError) and not _is_link_loop(ex):
                    raise                               # a programming error, not a file that cannot be deleted
                kept.append(e)
                problems.append(f"{p} could not be deleted: {ex}")
        for f in sorted(folders, key=lambda f: len(f.parts), reverse=True):
            try:
                f.rmdir()                                # only succeeds on an empty folder
            except OSError:
                pass
        return kept, problems

    def finish(self, status="ok"):
        if self.finished:
            raise RuntimeError("run manifest already written")
        m = dict(self.base, inputs=self.inputs, outputs=self.outputs, started_at=_iso(self.started),
                 finished_at=_iso(self.now()), status=status)
        path = self.dir / "run_manifest.json"
        try:
            rep = check_manifest(m, self.data_root, path)
        except RuntimeError as ex:                      # Python 3.12: Path.resolve() in the shared (frozen) check
            if not _is_link_loop(ex):                   # raises RuntimeError for a link loop; only that one is
                raise                                   # treated as a failed check
            rep = cm.Report()
            rep.error("C4.relative_paths", f"a recorded path cannot be resolved: {ex}")
        message = ""
        if rep.errors:                                  # no output of an invalid run may stay usable
            m["status"] = "failed"
            kept, problems = self._remove_outputs()
            self.outputs[:] = kept
            m["outputs"] = list(kept)
            message = "; ".join(f"[{c}] {msg}" for c, msg in rep.errors) + " (recorded outputs were deleted"
            message += "; cleanup problems: " + "; ".join(problems) + ")" if problems else ")"
        try:
            cm.write_json(path, m, exclusive=True)      # write-once: never replaces an existing manifest
        except OSError as ex:
            if message:
                _note(ex, f"the run manifest also failed contract 4: {message}")
            raise
        self.finished = True
        if message:
            raise ManifestError(message)
        return path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.finished:
            return False
        if exc_type is None:
            self.finish("ok")
            return False
        try:                                            # the run's own exception stays the one that propagates
            self.finish("failed")
        except Exception as fin:                        # noqa: BLE001 - reported on the original exception
            details = "\n".join([f"{type(fin).__name__}: {fin}", *getattr(fin, "__notes__", [])])
            _note(exc, f"run manifest finalization also failed: {details}")
        return False
