"""Load one reliability run and its scored inference run, joined for evaluation.

reliability_scores.csv (contract 2) is joined to predictions.csv (contract 1) on (inference_run_id, image_id),
never by row order, after the reliability run passes the contract-2 and contract-4 checks (and is marked ok) and
its scored inference run passes the contract-1 check. Only team_dev and team_final photos are evaluated:
diagnostic rows (GroceryStoreDataset splits) are dropped and never reported as results.

Each photo keeps its contract-1 fields, whether its prediction is wrong (pred_label != true_label), and its
group; every method configuration's score is parsed at full precision from its CSV text. Groups:
  known               label_kind is known
  grocery_unfamiliar  label_kind is unfamiliar and the code in UNF:<code> is mapped to this group
  out_of_domain       label_kind is unfamiliar and the code is mapped to this group
The mapping has one source: configs/collection/allowed_values.json under the config root (unfamiliar_codes_grocery
and unfamiliar_codes_out_of_domain), read and checked by src/collection/strata.py (unfamiliar_map). An inconsistent
collection config stops the run, and so does a final photo that cannot be placed in exactly one group: an unmapped
code, or an unfamiliar photo whose true_label is a category name rather than an UNF code (a category dropped from
the list). Development photos are only used when known, so they need no group otherwise."""
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from collection import strata as cstrata
from foundation import common as cm
from foundation.c4_checks import check_manifest

_VALIDATORS = str(cm.REPO_ROOT / "validators")
if _VALIDATORS not in sys.path:
    sys.path.insert(0, _VALIDATORS)
import validate_c1                                       # noqa: E402  (contract-1 validator)
import validate_c2                                       # noqa: E402  (contract-2 validator)

STRATA = ("known", cstrata.GROCERY, cstrata.OUT_OF_DOMAIN)
COLLECTION_ALLOWED = "configs/collection/allowed_values.json"     # the only unfamiliar-code map
UNFAMILIAR_STRATA = STRATA[1:]
ALL = "all"
C1_COLS = cm.contract_columns("c1_predictions", "predictions.csv")
C2_COLS = cm.contract_columns("c2_reliability_scores", "reliability_scores.csv")


class InputError(ValueError):
    """A run is missing, fails its contract check, or cannot be evaluated."""


@dataclass(frozen=True)
class Photo:
    """One team photo with the contract-1 fields evaluation uses."""
    image_id: str
    physical_item_id: str
    split: str
    condition: str
    true_label: str
    pred_label: str
    label_kind: str
    label_kind_at_collection: str
    category_list_id: str
    category_list_id_at_collection: str
    stratum: str                    # one of STRATA; None for an unfamiliar development photo

    @property
    def wrong(self):
        return self.pred_label != self.true_label


@dataclass(frozen=True)
class SplitData:
    """The photos of one team split, with each configuration's scores in photo order."""
    split: str
    photos: tuple
    scores: dict                    # method_config_id -> float64 array aligned with photos

    def __len__(self):
        return len(self.photos)

    def subset(self, keep):
        keep = np.asarray(keep, dtype=bool)
        return SplitData(self.split, tuple(p for p, k in zip(self.photos, keep) if k),
                         {cid: s[keep] for cid, s in self.scores.items()})

    def only(self, *strata):
        """The photos in the given groups."""
        return self.subset([p.stratum in strata for p in self.photos])

    @property
    def wrong(self):
        return np.array([p.wrong for p in self.photos], dtype=bool)

    @property
    def items(self):
        return np.array([p.physical_item_id for p in self.photos], dtype=object)

    @property
    def strata(self):
        return np.array([p.stratum for p in self.photos], dtype=object)


@dataclass(frozen=True)
class EvaluationData:
    """One reliability run joined to its scored inference run."""
    reliability_run_id: str
    inference_run_id: str
    classifier_run_id: str
    configs: dict                   # method_config_id -> method, in reliability_scores.csv order
    dev: SplitData                  # team_dev photos
    final: SplitData                # team_final photos
    label_kind_changes: tuple       # team photos (both splits) whose label_kind != label_kind_at_collection
    warnings: tuple                 # (check id, count, first message) from the contract checks
    inputs: tuple                   # files read, relative to the data root


def unfamiliar_map(config_root):
    """{code: group} from the collection config, via collection.strata.unfamiliar_strata; InputError when the
    file cannot be read or its code lists are inconsistent."""
    try:
        allowed = cm.load_json(Path(config_root) / COLLECTION_ALLOWED)
        return cstrata.unfamiliar_strata(allowed)
    except (OSError, ValueError) as ex:
        raise InputError(f"{COLLECTION_ALLOWED} cannot give the unfamiliar groups: {ex}") from None


def stratum_of(true_label, label_kind, unfamiliar):
    """The reporting group of one photo (see the module docstring); ValueError when it has none.
    `unfamiliar` is the {code: group} map from unfamiliar_map."""
    if label_kind == "known":
        return "known"
    if not cm.UNF_RE.match(true_label):
        raise ValueError(f"unfamiliar photo with true_label {true_label!r}: not an UNF:<code> label (a category "
                         f"dropped from the list), so its group is not decided")
    return cstrata.stratum_of(true_label, unfamiliar)


def _check(rep, what):
    if rep.errors:
        listed = "\n".join(f"  [{c}] {m}" for c, m in rep.errors[:20])
        more = f"\n  ... and {len(rep.errors) - 20} more" if len(rep.errors) > 20 else ""
        raise InputError(f"{what} fails its contract check ({len(rep.errors)} errors):\n{listed}{more}")


def _summarise(warnings):
    counts = Counter(c for c, _ in warnings)
    return tuple((c, n, next(m for k, m in warnings if k == c)) for c, n in sorted(counts.items()))


def load_evaluation_data(data_root, reliability_run_id, config_root=cm.REPO_ROOT):
    """Validate, read and join one reliability run and its scored inference run."""
    prob = cm.run_id_problem(reliability_run_id, "reliability")
    if prob:
        raise InputError(prob)
    unfamiliar = unfamiliar_map(config_root)
    data_root = Path(data_root)
    rel_rel = f"outputs/reliability/{reliability_run_id}"
    rel_dir = data_root / rel_rel
    if not rel_dir.is_dir():
        raise InputError(f"reliability run folder {rel_rel} does not exist under the data root")
    rep2 = validate_c2.validate(rel_dir, data_root, config_root)
    _check(rep2, f"reliability run {reliability_run_id}")
    manifest_path = rel_dir / "run_manifest.json"
    manifest = cm.load_json(manifest_path)
    _check(check_manifest(manifest, data_root, manifest_path), f"reliability run {reliability_run_id} manifest")
    if manifest.get("status") != "ok":
        raise InputError(f"reliability run {reliability_run_id} is marked {manifest.get('status')!r}, not 'ok'")

    inf_id = manifest["scored_inference_run_id"]
    inf_rel = f"outputs/inference/{inf_id}"
    rep1 = validate_c1.validate(data_root / inf_rel, config_root)
    _check(rep1, f"scored inference run {inf_id}")

    read = cm.Report()
    c1 = [r for _, r in cm.read_csv(data_root / inf_rel / "predictions.csv", C1_COLS, read, "C1")]
    c2 = [r for _, r in cm.read_csv(rel_dir / "reliability_scores.csv", C2_COLS, read, "C2")]
    _check(read, "the joined runs")

    configs, scores = {}, {}
    for r in c2:
        if r["diagnostic"] != "false" or r["split"] not in cm.TEAM_SPLITS:
            continue                                                    # diagnostic rows are never results
        configs.setdefault(r["method_config_id"], r["method"])
        key = (r["inference_run_id"], r["image_id"])
        scores.setdefault(r["method_config_id"], {})[key] = float(r["score"])     # full precision from text
    if not configs:
        raise InputError(f"reliability run {reliability_run_id} has no team_dev or team_final scores")

    splits, changes = {s: [] for s in cm.TEAM_SPLITS}, []
    for r in c1:
        if r["split"] not in cm.TEAM_SPLITS:
            continue
        try:
            stratum = stratum_of(r["true_label"], r["label_kind"], unfamiliar)
        except ValueError as ex:
            if r["split"] == "team_final":
                raise InputError(f"final photo {r['image_id']}: {ex}") from None
            stratum = None                                              # unfamiliar development photo: unused
        photo = Photo(image_id=r["image_id"], physical_item_id=r["physical_item_id"], split=r["split"],
                      condition=r["condition"], true_label=r["true_label"], pred_label=r["pred_label"],
                      label_kind=r["label_kind"], label_kind_at_collection=r["label_kind_at_collection"],
                      category_list_id=r["category_list_id"],
                      category_list_id_at_collection=r["category_list_id_at_collection"], stratum=stratum)
        splits[r["split"]].append(photo)
        if photo.label_kind != photo.label_kind_at_collection:
            changes.append(photo)

    def split_data(split):
        photos = splits[split]
        arrays = {}
        for cid in configs:
            try:                                                        # join on (inference_run_id, image_id)
                arrays[cid] = np.array([scores[cid][(inf_id, p.image_id)] for p in photos], dtype=np.float64)
            except KeyError as ex:
                raise InputError(f"{cid} has no score for photo {ex.args[0][1]}") from None
        return SplitData(split, tuple(photos), arrays)

    return EvaluationData(
        reliability_run_id=reliability_run_id, inference_run_id=inf_id,
        classifier_run_id=c1[0]["classifier_run_id"], configs=configs,
        dev=split_data("team_dev"), final=split_data("team_final"), label_kind_changes=tuple(changes),
        warnings=_summarise(rep2.warnings + rep1.warnings),
        inputs=(f"{rel_rel}/reliability_scores.csv", f"{rel_rel}/run_manifest.json",
                f"{inf_rel}/predictions.csv", f"{inf_rel}/run_manifest.json"))
