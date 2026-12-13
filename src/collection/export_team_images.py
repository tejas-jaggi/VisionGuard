"""Collection export run: validated collection manifest -> team_images.csv (contract 3) + run manifest.

Usage: python src/collection/export_team_images.py MANIFEST_CSV [--config configs/collection/export-v1.json]
                                                     [--data-root DIR] [--config-root DIR]
MANIFEST_CSV must lie under DATA_ROOT (VG_DATA_ROOT). Output:
    DATA_ROOT/outputs/collection_export/<col_run_id>/team_images.csv and run_manifest.json

The export is refused (exit 1, nothing written, no run folder created) unless the manifest validates as
PASS: pilot rows, unverified labels, a missing or unknown category_list_id_at_collection and a physical
item in both team splits all refuse the export. ID-card photos and rejected takes are never exported.
Several collection-time category lists in one export are refused until the team decides how a
collection run manifest records them.

category_list_id_at_collection is copied from the manifest unchanged; label_kind_at_collection is derived
from that list. The written file is checked with the contract-3 validator before the run is marked ok.

Results (printed last; exit 0 only for OK):
    RESULT: OK       the export run finished and its manifest is status ok.
    RESULT: REFUSED  nothing was exported and no run folder exists (the manifest was refused, or Run.start
                     refused the run, for example a data root inside the repository).
    RESULT: FAILED   the run started and its folder holds a run manifest with status failed. If the contract-3
                     self-check failed, team_images.csv is kept and listed as failure evidence; if the final
                     contract-4 check failed, the recorded outputs were deleted and the error says so.
Any other error is not caught: it ends the command with a traceback."""
import argparse
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validators"))
from foundation import common as cm                    # noqa: E402
from foundation import run_manifest as rm              # noqa: E402
from collection import validate_manifest as vm         # noqa: E402
from collection import strata as st                    # noqa: E402
import validate_c3                                      # noqa: E402  (contract-3 validator, used as a self-check)

C3_COLS = cm.contract_columns("c3_team_images", "team_images.csv")
DEFAULT_CONFIG = "configs/collection/export-v1.json"


class ExportRefused(RuntimeError):
    """The manifest cannot be exported; nothing was written."""


class ExportFailed(RuntimeError):
    """The export run started, but the written team_images.csv failed the contract-3 self-check. The run is
    recorded as failed and the file stays listed in its manifest as failure evidence (unless the final contract-4
    check also failed and removed it; that failure is attached as a note). csv_path is the file's location."""

    def __init__(self, message, csv_path):
        super().__init__(message)
        self.csv_path = Path(csv_path)


def _manifest_rel(manifest_path, data_root):
    """The manifest's path relative to the data root, or ExportRefused if it lies outside."""
    root, mp = Path(data_root).resolve(), Path(manifest_path).resolve()
    if not mp.is_relative_to(root):
        raise ExportRefused(f"manifest {manifest_path} must lie under the data root {root}")
    return mp.relative_to(root).as_posix()


def build_rows(rows, col_run_id, images_dir, spec, lists):
    """Turn validated manifest rows into contract-3 rows: usable item photos only."""
    out = []
    for _, r in rows:
        if r["capture_type"] != "photo" or r["usable"] != "yes":
            continue
        lid = r["category_list_id_at_collection"]
        label = r["gsd_class"] if r["kind"] == "K" else f"UNF:{r['unfamiliar_type']}"
        out.append({"col_run_id": col_run_id, "image_id": r["photo_id"], "physical_item_id": r["item_id"],
                    "split": r["role"], "true_label": label, "category_list_id_at_collection": lid,
                    "label_kind_at_collection": "known" if label in lists[lid] else "unfamiliar",
                    "condition": r["condition"], "relative_path": vm.photo_relpath(images_dir, r["photo_id"], spec),
                    "sha256": r["sha256"], "label_source": r["label_source"], "collector": r["collector"],
                    "verifier": r["verifier"], "captured_date": r["captured_date"]})
    return out


def export(manifest_path, data_root, config_path=DEFAULT_CONFIG, config_root=cm.REPO_ROOT, out=None, **run_kw):
    """Run one export. Returns the run folder. Raises ExportRefused before anything is written, and
    run_manifest.StartRefused if Run.start refuses the run (no folder is created); once the run has started,
    ExportFailed for a failed contract-3 self-check and run_manifest.ManifestError for a failed final check.

    run_kw is passed to Run.start (tests inject git_info, now and rand)."""
    out = out or sys.stdout
    config_root = Path(config_root)
    prob = cm.path_problem(config_path)
    if prob or not config_path.startswith("configs/collection/") or not config_path.endswith(".json"):
        raise ExportRefused(f"config must be a configs/collection/....json path ({prob or config_path})")
    try:
        cfg = cm.load_json(cm.resolve_inside(config_root, config_path))
        spec = cm.load_json(cm.resolve_inside(config_root, cfg.get("manifest_spec", vm.SPEC_PATH)))
    except (OSError, ValueError) as ex:
        raise ExportRefused(f"cannot read export config: {ex}") from None
    images_dir = cfg.get("images_dir", vm.DEFAULT_IMAGES_DIR)
    manifest_rel = _manifest_rel(manifest_path, data_root)

    rep, rows = vm.validate(manifest_path, data_root, config_root, images_dir)
    if rep.status != "PASS":
        buf = io.StringIO()
        rep.finish(buf)
        # the validator's report is indented, so the command's own RESULT line stays the only one
        report = "".join("    " + line for line in buf.getvalue().rstrip().splitlines(keepends=True))
        raise ExportRefused(f"manifest is {rep.status}; nothing exported\n{report}")

    usable = [(ln, r) for ln, r in rows if r["capture_type"] == "photo" and r["usable"] == "yes"]
    if not usable:
        raise ExportRefused("manifest has no usable item photos; nothing exported")
    list_ids = sorted({r["category_list_id_at_collection"] for _, r in usable})
    print(f"INFO category lists in this export: {', '.join(list_ids)}", file=out)
    if len(list_ids) > 1:
        raise ExportRefused(f"{len(list_ids)} collection-time category lists ({', '.join(list_ids)}) in one export; "
                            "several lists are not supported until the team decides how the run manifest records them")
    lists = {lid: cm.load_category_list(config_root, lid) for lid in list_ids}
    skipped = len(rows) - len(usable)

    with rm.Run.start("collection_export", config_path, data_root=data_root, seeds={}, device="cpu",
                      repo_root=config_root, category_list_id=list_ids[0], **run_kw) as run:
        c3_rows = build_rows(rows, run.run_id, images_dir, spec, lists)
        csv_path = run.dir / "team_images.csv"
        cm.write_csv(csv_path, C3_COLS, c3_rows)
        run.add_input(manifest_rel)
        for r in c3_rows:
            run.add_input(r["relative_path"])
        run.add_output("team_images.csv")
        check = validate_c3.validate(csv_path, data_root, config_root)
        if check.errors:
            buf = io.StringIO()
            check.finish(buf)
            # the validator's report is indented, so the command's own RESULT line stays the only one
            report = "".join("    " + line for line in buf.getvalue().splitlines(keepends=True))
            raise ExportFailed("written team_images.csv fails contract 3 (run marked failed)\n" + report, csv_path)
    print(f"INFO exported {len(c3_rows)} usable item photos; skipped {skipped} ID-card photos and rejected takes",
          file=out)
    unf = [r["true_label"] for r in c3_rows if r["true_label"].startswith(st.UNF_PREFIX)]
    if unf:
        strata = st.unfamiliar_strata(cm.load_json(config_root / "configs" / "collection" / "allowed_values.json"))
        counts = {s: sum(1 for lab in unf if st.stratum_of(lab, strata) == s) for s in st.KEYS}
        print("INFO unfamiliar photos by stratum: " + ", ".join(f"{s} {n}" for s, n in counts.items()), file=out)
    print(f"RESULT: OK {run.dir.relative_to(Path(data_root).resolve()).as_posix()}/team_images.csv", file=out)
    return run.dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest_csv")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="export config, relative to the config root")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"))
    ap.add_argument("--config-root", default=str(cm.REPO_ROOT))
    a = ap.parse_args(argv)
    if not a.data_root:
        print("ERROR [EXPORT.data_root] --data-root not given and VG_DATA_ROOT is not set\nRESULT: REFUSED")
        return 1
    try:
        export(a.manifest_csv, a.data_root, a.config, a.config_root)
    except ExportRefused as ex:
        print(f"ERROR [EXPORT.refused] {ex}\nRESULT: REFUSED")
        return 1
    except rm.StartRefused as ex:                       # refused before any run folder was created
        print(f"ERROR [EXPORT.run_start] {ex}\nRESULT: REFUSED")
        return 1
    except ExportFailed as ex:                          # the run started; its folder records it as failed
        name, folder = ex.csv_path.name, ex.csv_path.parent.name
        print(f"ERROR [EXPORT.failed] {ex}")
        if ex.csv_path.is_file():                       # say only what is true on disk now
            print(f"INFO {name} is kept in the failed run folder {folder} as failure evidence")
        else:
            print(f"INFO {name} is NOT in the failed run folder {folder}")
        _print_notes(ex)
        print("RESULT: FAILED")
        return 1
    except rm.ManifestError as ex:                      # final contract-4 check failed; its message says what
        print(f"ERROR [EXPORT.failed] {ex}")             # happened to the recorded outputs
        _print_notes(ex)
        print("RESULT: FAILED")
        return 1
    return 0


def _print_notes(ex):
    for note in getattr(ex, "__notes__", []):
        print(f"NOTE: {note}")


if __name__ == "__main__":
    sys.exit(main())
