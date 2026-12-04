"""Load one reliability run and its scored inference run, joined for evaluation.

reliability_scores.csv (contract 2) is joined to predictions.csv (contract 1) on (inference_run_id, image_id),
never by row order, after both files pass their validators. Only team_dev and team_final rows are evaluated:
diagnostic rows (GroceryStoreDataset splits) are dropped and never reported as results.

Each joined row keeps image_id, physical_item_id, split, condition, method, method_config_id, the score
(parsed at full precision from its CSV text), correct (pred_label == true_label), label_kind,
label_kind_at_collection and the photo's stratum:
  known               label_kind is known
  grocery_unfamiliar  label_kind is unfamiliar and the code in UNF:<code> is mapped to this stratum
  out_of_domain       label_kind is unfamiliar and the code is mapped to this stratum
The mapping comes from the evaluation config. An unfamiliar photo without a mapped code stops the run."""
from dataclasses import dataclass

from foundation import common as cm

STRATA = ("known", "grocery_unfamiliar", "out_of_domain")


@dataclass(frozen=True)
class EvaluationData:
    """The joined rows of one reliability run: one per (image_id, method, method_config_id)."""
    reliability_run_id: str
    inference_run_id: str
    classifier_run_id: str
    rows: list


def load_evaluation_data(data_root, reliability_run_id, unfamiliar_strata, config_root=cm.REPO_ROOT):
    """Validate, read and join one reliability run and its scored inference run."""
    raise NotImplementedError("not implemented yet")


def stratum_of(true_label, label_kind, unfamiliar_strata):
    """The reporting stratum of one photo (see the module docstring); ValueError for an unmapped photo."""
    raise NotImplementedError("not implemented yet")


def label_kind_changes(data):
    """Photos whose label_kind differs from label_kind_at_collection; the report lists every one."""
    raise NotImplementedError("not implemented yet")
