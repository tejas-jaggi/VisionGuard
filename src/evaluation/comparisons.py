"""The three primary comparisons: differences in AURC on known final photos,
delta = AURC(first) - AURC(second), so a negative delta favours the first configuration.

  1. lr-scores-features-v1   vs  baseline-top1-v1
  2. mlp-scores-features-v1  vs  baseline-top1-v1
  3. lr-scores-features-v1   vs  lr-scores-only-v1

Interval: paired bootstrap over physical items. Each resample draws physical_item_id values with replacement and
keeps all photos of an item together. Every method configuration is evaluated on the same resample, and each AURC
is recomputed in full. 10,000 resamples with a recorded seed; the 95% percentile interval (numpy's default linear
interpolation), labelled approximate.

Resamples with no errors are kept, never dropped or redrawn: both AURCs are then 0. Each interval is reported
with the number of errors among known final photos, the number of items with at least one error, the share of
resamples with no errors, and the share of resamples in which error-detection AUROC is undefined.

No p-value is computed: no hypothesis test has been agreed. The bootstrap tail count is not a p-value either,
because it is not computed under a null hypothesis. Results are never described as "significant", "not
significant" or "equivalent". When an interval contains 0, the report says INTERVAL_INCLUDES_ZERO, and every
interval carries INTERVAL_CAVEAT.

R3 also needs an interval for each configuration's error-detection AUROC on known final photos (FIGURE_REQUESTS.md):
paired_item_auroc draws the same item resamples as paired_item_bootstrap (same item order and seed, through
item_resample_counts), recomputes AUROC in full on each, and gives the same approximate percentile interval over the
resamples in which AUROC is defined. A resample without both a correct and a wrong prediction has no AUROC: it is
counted and reported, never entered as 0. This is an interval for one configuration, not a test.

Every other comparison is descriptive."""
from dataclasses import dataclass

import numpy as np

from evaluation import metrics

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
_CHUNK = 1_000                      # resamples evaluated at a time (bounds memory; results do not depend on it)


@dataclass(frozen=True)
class Comparison:
    """One primary comparison on known final photos, with its bootstrap interval and the counts reported beside it."""
    first: str                          # method_config_id
    second: str                         # method_config_id
    delta: float                        # AURC(first) - AURC(second) on the observed photos
    low: float                          # approximate percentile interval
    high: float
    level: float
    n_resamples: int
    seed: int
    photos: int                         # known final photos
    items: int                          # their physical items
    known_final_errors: int             # errors among known final photos
    items_with_errors: int              # physical items with at least one error
    zero_error_resamples: int           # resamples with no errors (kept; both AURCs 0)
    undefined_auroc_resamples: int      # resamples in which error-detection AUROC is undefined

    @property
    def includes_zero(self):
        return self.low <= 0.0 <= self.high


@dataclass(frozen=True)
class AurocInterval:
    """One configuration's error-detection AUROC on known final photos with its bootstrap interval."""
    method_config_id: str
    value: float                        # on the observed photos (NaN without both classes)
    low: float                          # approximate percentile interval over the defined resamples (NaN if none)
    high: float
    level: float
    n_resamples: int
    seed: int
    undefined_resamples: int            # resamples without both a correct and a wrong prediction (left out)


def item_resample_counts(n_items, n_resamples, seed):
    """(resamples x items) matrix: how many times each item is drawn in each resample (items drawn with
    replacement, n_items draws per resample)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_items, size=(n_resamples, n_items))
    flat = (draws + n_items * np.arange(n_resamples)[:, None]).ravel()
    return np.bincount(flat, minlength=n_resamples * n_items).reshape(n_resamples, n_items)


def paired_item_bootstrap(scores, errors, items, n_resamples, seed, level=CI_LEVEL, pairs=PRIMARY_COMPARISONS):
    """One Comparison per pair, all computed from the same resamples.

    `scores` maps each method_config_id to its known-final scores; `errors` and `items` give, for the same photos
    in the same order, whether the classifier's prediction is wrong and the photo's physical_item_id."""
    errors = np.asarray(errors, dtype=bool)
    items = np.asarray(items, dtype=object)
    needed = list(dict.fromkeys(c for pair in pairs for c in pair))
    missing = [c for c in needed if c not in scores]
    if missing:
        raise ValueError(f"no scores for {missing}")
    if not len(errors) or any(len(scores[c]) != len(errors) for c in needed) or len(items) != len(errors):
        raise ValueError("scores, errors and items must describe the same, non-empty set of photos")
    if n_resamples < 1 or not 0.0 < level < 1.0:
        raise ValueError("n_resamples must be >= 1 and level in (0, 1)")

    item_ids, item_of_photo = np.unique(items.astype(str), return_inverse=True)
    counts = item_resample_counts(len(item_ids), n_resamples, seed)
    resampled = {c: np.empty(n_resamples) for c in needed}
    zero_errors = undefined_auroc = 0
    for start in range(0, n_resamples, _CHUNK):
        w = counts[start:start + _CHUNK][:, item_of_photo].astype(np.float64)      # photo weights
        for c in needed:
            resampled[c][start:start + _CHUNK] = metrics.aurc_resampled(scores[c], errors, w)
        wrong_w, correct_w = w @ errors, w @ ~errors
        zero_errors += int((wrong_w == 0).sum())
        undefined_auroc += int(((wrong_w == 0) | (correct_w == 0)).sum())

    lo_q, hi_q = 100.0 * (1.0 - level) / 2.0, 100.0 * (1.0 + level) / 2.0
    common = dict(level=level, n_resamples=n_resamples, seed=seed, photos=len(errors), items=len(item_ids),
                  known_final_errors=int(errors.sum()), items_with_errors=len(set(items[errors].astype(str))),
                  zero_error_resamples=zero_errors, undefined_auroc_resamples=undefined_auroc)
    out = []
    for first, second in pairs:
        deltas = resampled[first] - resampled[second]
        low, high = np.percentile(deltas, [lo_q, hi_q])
        out.append(Comparison(first=first, second=second,
                              delta=metrics.aurc(scores[first], errors) - metrics.aurc(scores[second], errors),
                              low=float(low), high=float(high), **common))
    return out


def paired_item_auroc(scores, errors, items, n_resamples, seed, level=CI_LEVEL):
    """{method_config_id: AurocInterval} for every configuration in `scores`, all from the same item resamples as
    paired_item_bootstrap with the same seed (see the module docstring)."""
    errors = np.asarray(errors, dtype=bool)
    items = np.asarray(items, dtype=object)
    if not len(errors) or any(len(s) != len(errors) for s in scores.values()) or len(items) != len(errors):
        raise ValueError("scores, errors and items must describe the same, non-empty set of photos")
    if n_resamples < 1 or not 0.0 < level < 1.0:
        raise ValueError("n_resamples must be >= 1 and level in (0, 1)")
    item_ids, item_of_photo = np.unique(items.astype(str), return_inverse=True)
    counts = item_resample_counts(len(item_ids), n_resamples, seed)
    resampled = {c: np.empty(n_resamples) for c in scores}
    for start in range(0, n_resamples, _CHUNK):
        w = counts[start:start + _CHUNK][:, item_of_photo].astype(np.float64)
        for c in scores:
            resampled[c][start:start + _CHUNK] = metrics.auroc_resampled(scores[c], ~errors, w)
    lo_q, hi_q = 100.0 * (1.0 - level) / 2.0, 100.0 * (1.0 + level) / 2.0
    out = {}
    for c, values in resampled.items():
        defined = values[~np.isnan(values)]
        low, high = (np.percentile(defined, [lo_q, hi_q]) if len(defined) else (np.nan, np.nan))
        out[c] = AurocInterval(method_config_id=c, value=metrics.error_detection_auroc(scores[c], errors),
                               low=float(low), high=float(high), level=level, n_resamples=n_resamples, seed=seed,
                               undefined_resamples=int(n_resamples - len(defined)))
    return out
