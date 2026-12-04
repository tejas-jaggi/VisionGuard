"""The three primary comparisons: differences in AURC on known final photos,
delta = AURC(first) - AURC(second), so a negative delta favours the first configuration.

  1. lr-scores-features-v1   vs  baseline-top1-v1
  2. mlp-scores-features-v1  vs  baseline-top1-v1
  3. lr-scores-features-v1   vs  lr-scores-only-v1

Interval: paired bootstrap over physical items. Each resample draws physical_item_id values with replacement and
keeps all photos of an item together. Every method configuration is evaluated on the same resample, and each AURC
is recomputed in full. 10,000 resamples with a recorded seed; the 95% percentile interval, labelled approximate.

Resamples with no errors are kept, never dropped or redrawn: both AURCs are then 0. Each interval is reported
with the number of errors among known final photos, the number of items with at least one error, the share of
resamples with no errors, and the share of resamples in which error-detection AUROC is undefined.

No p-value is computed: no hypothesis test has been agreed. The bootstrap tail count is not a p-value either,
because it is not computed under a null hypothesis. Results are never described as "significant", "not
significant" or "equivalent". When an interval contains 0, the report says INTERVAL_INCLUDES_ZERO, and every
interval carries INTERVAL_CAVEAT.

Every other comparison is descriptive."""
from dataclasses import dataclass

N_BOOTSTRAP = 10_000
CI_LEVEL = 0.95
PRIMARY_COMPARISONS = (
    ("lr-scores-features-v1", "baseline-top1-v1"),
    ("mlp-scores-features-v1", "baseline-top1-v1"),
    ("lr-scores-features-v1", "lr-scores-only-v1"),
)
INTERVAL_INCLUDES_ZERO = "the interval includes 0"
INTERVAL_CAVEAT = ("approximate interval: percentile intervals can be unstable, and too narrow, when few items have "
                   "errors; they are conditional on the trained models and on the items and categories sampled")


@dataclass(frozen=True)
class Comparison:
    """One primary comparison on known final photos, with its bootstrap interval and the counts reported beside it."""
    first: str                          # method_config_id
    second: str                         # method_config_id
    delta: float                        # AURC(first) - AURC(second) on the observed photos
    low: float                          # approximate percentile interval
    high: float
    n_resamples: int
    seed: int
    known_final_errors: int             # errors among known final photos
    items_with_errors: int              # physical items with at least one error
    zero_error_resamples: int           # resamples with no errors (kept; both AURCs 0)
    undefined_auroc_resamples: int      # resamples in which error-detection AUROC is undefined


def paired_item_bootstrap(scores, errors, items, n_resamples, seed, level=CI_LEVEL):
    """One Comparison per pair in PRIMARY_COMPARISONS, all computed from the same resamples.

    `scores` maps each method_config_id to its known-final scores; `errors` and `items` give, for the same photos
    in the same order, whether the classifier's prediction is wrong and the photo's physical_item_id."""
    raise NotImplementedError("not implemented yet")
