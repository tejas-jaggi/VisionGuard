"""Read one inference run (contract 1) for the reliability stage.

The run folder VG_DATA_ROOT/outputs/inference/<inference_run_id>/ holds predictions.csv, arrays.npz and
run_manifest.json. A run is read only after it passes the contract-1 validator, and the arrays are joined to
the CSV rows by image_id, never by row order. CSV values keep their exact text (top1_prob in particular), so
nothing is reformatted on its way into contract 2.

Model inputs, the same for logistic regression and the MLP:
  'scores'           the complete softmax vector of the row's logits, columns in category-list order
  'scores+features'  that vector followed by the row's image features
No derived scores (top-1 probability, margin, entropy) are added."""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from foundation import common as cm

_VALIDATORS = str(cm.REPO_ROOT / "validators")
if _VALIDATORS not in sys.path:
    sys.path.insert(0, _VALIDATORS)
import validate_c1                                       # noqa: E402  (contract-1 validator, run on every input)

INPUT_SETS = ("scores", "scores+features")
C1_COLS = cm.contract_columns("c1_predictions", "predictions.csv")


class InputError(ValueError):
    """An inference run is missing, or fails the contract-1 check."""


@dataclass(frozen=True)
class InferenceRun:
    """One validated inference run. Row i of `logits` and `features` belongs to `rows[i]`."""
    run_id: str
    rows: list              # predictions.csv rows as dicts of CSV text, in file order
    logits: np.ndarray      # float32, N x K, columns in category-list order
    features: np.ndarray    # float32, N x d
    manifest: dict          # the run's run_manifest.json

    @property
    def classifier_run_id(self):
        return self.rows[0]["classifier_run_id"]

    @property
    def category_list_id(self):
        return self.rows[0]["category_list_id"]


def run_folder(inference_run_id):
    """The run's folder relative to the data root (POSIX form, as recorded in run manifests)."""
    return f"outputs/inference/{inference_run_id}"


def load_inference_run(data_root, inference_run_id, config_root=cm.REPO_ROOT):
    """Validate and read one inference run; raise InputError naming the failed contract-1 checks."""
    prob = cm.run_id_problem(inference_run_id, "inference")
    if prob:
        raise InputError(prob)
    run_dir = Path(data_root) / run_folder(inference_run_id)
    if not run_dir.is_dir():
        raise InputError(f"inference run folder {run_folder(inference_run_id)} does not exist "
                         f"under the data root")
    rep = validate_c1.validate(run_dir, config_root)
    if rep.errors:
        listed = "\n".join(f"  [{c}] {m}" for c, m in rep.errors[:20])
        more = f"\n  ... and {len(rep.errors) - 20} more" if len(rep.errors) > 20 else ""
        raise InputError(f"inference run {inference_run_id} fails the contract-1 check "
                         f"({len(rep.errors)} errors):\n{listed}{more}")

    read_rep = cm.Report()
    rows = [r for _, r in cm.read_csv(run_dir / "predictions.csv", C1_COLS, read_rep, "C1")]
    if rows[0]["inference_run_id"] != inference_run_id:
        raise InputError(f"folder {inference_run_id} holds inference run {rows[0]['inference_run_id']}")
    arrays = cm.load_npz(run_dir / "arrays.npz")
    position = {image_id: i for i, image_id in enumerate(arrays["image_id"].tolist())}
    order = np.array([position[r["image_id"]] for r in rows], dtype=np.int64)       # join by image_id
    return InferenceRun(run_id=inference_run_id, rows=rows, logits=arrays["logits"][order],
                        features=arrays["features"][order],
                        manifest=cm.load_json(run_dir / "run_manifest.json"))


def softmax_scores(logits):
    """Row-wise softmax of `logits`, computed in float64; columns stay in category-list order."""
    x = np.asarray(logits, dtype=np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def model_inputs(run, row_indices, input_set):
    """Input matrix (float64) for the given rows of `run`, for one of INPUT_SETS (see the module docstring)."""
    idx = np.asarray(row_indices, dtype=np.int64)
    scores = softmax_scores(run.logits[idx])
    if input_set == "scores":
        return scores
    if input_set == "scores+features":
        return np.hstack([scores, run.features[idx].astype(np.float64)])
    raise ValueError(f"unknown input set {input_set!r}; expected one of {INPUT_SETS}")
