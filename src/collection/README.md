# Collection tooling

Turns the team's photo log (the collection manifest) into `team_images.csv` (contract 3), which the classifier reads for inference.

| File | What it does |
|---|---|
| `configs/collection/manifest_spec.json` | Manifest format: 23 columns (the pilot manifest's 21 plus `label_source` and `category_list_id_at_collection`), allowed values, naming and required-field rules |
| `configs/collection/export-v1.json` | Export run config: which manifest spec to use and where photos live under `VG_DATA_ROOT` |
| `validate_manifest.py` | Checks a manifest and every photo it lists. Exit 0 = PASS, 1 = FAIL, 2 = INCOMPLETE (labels still awaiting verification) |
| `export_team_images.py` | Collection export run: validated manifest to `outputs/collection_export/<col_run_id>/team_images.csv` plus `run_manifest.json` |

## Usage

The manifest and photos live under `VG_DATA_ROOT`, never in Git. Photos are named `<photo_id>.jpg` in `team_photos/images/` (set in the export config).

```
python src/collection/validate_manifest.py "$VG_DATA_ROOT/team_photos/collection_manifest.csv"
python src/collection/export_team_images.py "$VG_DATA_ROOT/team_photos/collection_manifest.csv"
python validators/validate_c3.py "$VG_DATA_ROOT/outputs/collection_export/<col_run_id>/team_images.csv"
```

## What the manifest validator checks

- Exact header; unique `photo_id`; item IDs `C-<K|U>-<CODE>-<NN>`; photo IDs `<item>_<condition>_<take>` (item photos) or `<item>_ID_<take>` (ID-card photos).
- No pilot rows (`P-...`, phase `P`) and no pilot-only role values (`dev`, `test`).
- Known items name a class in their collection-time category list; unfamiliar items use a configured unfamiliar code.
- Every row of one item agrees on kind, label, role and category list; an item is never in both `team_dev` and `team_final`; unfamiliar items are never in `team_dev`.
- Collector and verifier are initials, and never the same person (case, spaces and dots ignored).
- Every usable photo exists, is a JPEG that fully decodes, has no GPS coordinates and matches its `sha256`. Rejected takes are checked too when their file is present. No file content appears twice.
- A usable item photo without a verifier or with `label_verified` other than `yes` makes the result INCOMPLETE.

## What the exporter does

- Refuses (exit 1, nothing written, no run folder) unless the manifest validates as PASS, so pilot rows, unverified labels, a missing or unknown category list, an item in both splits and an unfamiliar item in `team_dev` all refuse the export.
- Refuses an export that mixes several collection-time category lists, until the team decides how the run manifest records them.
- Exports usable item photos only. ID-card photos and rejected takes are never exported.
- Copies `category_list_id_at_collection` unchanged and derives `label_kind_at_collection` from that list.
- Records the run with the run-manifest helper, then checks the written file with the contract-3 validator.

The tests (`tests/test_collection_manifest.py`, `tests/test_collection_export.py`) use generated noise JPEGs and fictional initials only.
