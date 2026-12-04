# Collection tooling

Turns the team's photo log (the collection manifest) into `team_images.csv` (contract 3), which the classifier reads for inference.

| File | What it does |
|---|---|
| `configs/collection/manifest_spec.json` | Manifest format: 23 columns (the pilot manifest's 21 plus `label_source` and `category_list_id_at_collection`), allowed values, naming and required-field rules |
| `configs/collection/export-v1.json` | Export run config: which manifest spec to use and where photos live under `VG_DATA_ROOT` |
| `validate_manifest.py` | Checks a manifest and every photo it lists. Exit 0 = PASS, 1 = FAIL, 2 = INCOMPLETE (labels still awaiting verification) |
| `strata.py` | Grocery-unfamiliar vs out-of-domain mapping for `UNF:<code>` labels (config only), and the count-based prevalence-curve inputs (`unfamiliar_acceptance`, `prevalence_point`) |
| `export_team_images.py` | Collection export run: validated manifest to `outputs/collection_export/<col_run_id>/team_images.csv` plus `run_manifest.json` |

## Usage

The manifest and photos live under `VG_DATA_ROOT`, never in Git. Photos are named `<photo_id>.jpg` in `team_photos/images/` (set in the export config).

```
python src/collection/validate_manifest.py "$VG_DATA_ROOT/team_photos/collection_manifest.csv"
python src/collection/export_team_images.py "$VG_DATA_ROOT/team_photos/collection_manifest.csv"
python validators/validate_c3.py "$VG_DATA_ROOT/outputs/collection_export/<col_run_id>/team_images.csv"
```

## What the manifest validator checks

- Exact header; unique `photo_id`; item IDs `C-<K|U>-<CODE>-<NN>`; photo IDs `<item>_<condition>_<take>`; ID-card rows use condition `IDC` (`<item>_IDC_<take>`). Values follow the pilot kit: `kind` K/U, `capture_type` photo/idcard, `usable` yes/no, `label_verified` blank or yes.
- No pilot rows (`P-...`, phase `P`) and no pilot-only role values (`dev`, `test`).
- Known items name a class in their collection-time category list; unfamiliar items use a configured unfamiliar code.
- Every row of one item agrees on kind, label, role and category list; an item is never in both `team_dev` and `team_final`; unfamiliar items are never in `team_dev`.
- Collector and verifier are initials, and never the same person (case, spaces and dots ignored).
- Every usable photo exists, is a JPEG that fully decodes, has no GPS coordinates and matches its `sha256`; no two usable photos share content.
- Rejected takes are skipped, not fatal: a missing file is fine and decode, `sha256` or duplicate problems are warnings. GPS coordinates fail in any present file, because every file sits in shared storage.
- Unfamiliar strata: `unfamiliar_codes_grocery` and `unfamiliar_codes_out_of_domain` in `configs/collection/allowed_values.json` must share no code and together equal `unfamiliar_codes`. `true_label` stays `UNF:<code>` (contract 3 unchanged); `src/collection/strata.py` maps a label to its stratum for reporting.
- Item codes: a known item's code must be in `known_item_codes` (`configs/collection/allowed_values.json`, copied from the pilot kit's map) and its `gsd_class` must equal that class; an unfamiliar item's `unfamiliar_type` must equal the code in its `item_id`.
- Config problems (missing or wrongly typed lists, codes that are not 4 upper-case letters) are reported as errors, never a crash.
- A file that does not decode is still checked for GPS from its metadata; if that is impossible (e.g. a HEIC renamed `.jpg`), it fails because location cannot be ruled out.
- A usable item photo with no verifier or a blank `label_verified` makes the result INCOMPLETE. Any other `label_verified` value (e.g. `no`), or `yes` without a verifier, fails: resolve the disagreement and log it.

## What the exporter does

- Refuses (exit 1, nothing written, no run folder) unless the manifest validates as PASS, so pilot rows, unverified labels, a missing or unknown category list, an item in both splits and an unfamiliar item in `team_dev` all refuse the export.
- Refuses an export that mixes several collection-time category lists, until the team decides how the run manifest records them.
- Exports usable item photos only. ID-card photos and rejected takes are never exported.
- Copies `category_list_id_at_collection` unchanged and derives `label_kind_at_collection` from that list.
- Records the run with the run-manifest helper, then checks the written file with the contract-3 validator.

The tests (`tests/test_collection_manifest.py`, `tests/test_collection_export.py`) use generated noise JPEGs and fictional initials only.
