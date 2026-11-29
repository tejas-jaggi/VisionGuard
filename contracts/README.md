# Data contracts

Machine-readable specifications of the four files that pass between VisionGuard stages. The validators in `validators/` read their column lists from these files, so the JSON here is the single source for column names, order and required status.

| File | Contract | Produced by | Read by |
|---|---|---|---|
| `c1_predictions.json` | C1: `predictions.csv` + `arrays.npz` | inference run | reliability, evaluation |
| `c2_reliability_scores.json` | C2: `reliability_scores.csv` | reliability run | evaluation |
| `c3_team_images.json` | C3: `team_images.csv` | collection export run | inference |
| `c4_run_manifest.json` | C4: `run_manifest.json`, one per run | every run (via `src/foundation/run_manifest.py`) | everyone |
| `category_list.json` | category-list file format | — | C1, C3 validators |
| `approval_record.json` | label-kind approval record format | — | C1 validator |

## Conventions

- **Formats:** CSV (UTF-8, header row, comma-separated) for tables, NumPy `.npz` for arrays, JSON for configs and run manifests. Columns must appear exactly in the listed order.
- **`required`:** `R` = always required; `O` = optional (column present, cell may be blank); `R_team` = required on team rows and blank on GSD rows. In C4, `required_for`, `optional_for` and `required_except` list the stages.
- **Joins** are by ID, never by row order: C2 joins C1 on (`inference_run_id`, `image_id`); `arrays.npz` joins `predictions.csv` on `image_id`.
- **Paths** are relative and never absolute: data paths to `VG_DATA_ROOT`, configuration paths (`config_path`, approval records) to the repository root.
- **Run IDs:** `<code>-<YYYYMMDD>-<HHMMSS>-<4 hex>`, with codes `clf`, `inf`, `rel`, `eval`, `col`. Run folders `VG_DATA_ROOT/outputs/<stage>/<run_id>/` are write-once.
- **Provisional values** (category-list contents, unfamiliar codes, condition codes, reliability-training sources) are read from files under `configs/`, never hard-coded. Changing them is a config change, not a format change.

## Validating a file

Each validator exits 0 on pass and 1 on fail, printing one `ERROR [<check_id>] …` line per fault (and `WARN [<check_id>] …` for warnings). Validators never modify their inputs.

```
python validators/validate_c1.py <VG_DATA_ROOT>/outputs/inference/<inference_run_id>
python validators/validate_c2.py <VG_DATA_ROOT>/outputs/reliability/<reliability_run_id>
python validators/validate_c3.py <VG_DATA_ROOT>/outputs/collection_export/<col_run_id>/team_images.csv
python validators/validate_c4.py <VG_DATA_ROOT>/outputs/<stage>/<run_id>/run_manifest.json
```

`--data-root` defaults to the `VG_DATA_ROOT` environment variable; `--config-root` defaults to this repository.
