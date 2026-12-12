"""Selective-prediction metrics. A photo is accepted when its score >= tau; an error is an accepted photo whose
classifier prediction is wrong. N = photos, A = accepted photos, E = accepted errors.

  coverage             A / N
  selective risk       E / A; undefined (NaN) when A = 0, never 0. Selective accuracy = (A - E) / A
  risk-coverage curve  (tau, A, E) at every distinct score, highest score first; photos with equal scores are
                       accepted together
  AURC                 sum over distinct-score groups g, highest score first, of (n_g / N) * (E_g / A_g), where
                       A_g and E_g count accepted photos and errors cumulatively up to and including group g.
                       Hand check: scores [0.9, 0.9, 0.8, 0.7] with errors [no, yes, no, yes] give 11/24 = 0.4583
  AUROC                probability that a random positive scores above a random negative, ties counting 1/2;
                       undefined (NaN) unless both classes are present.
                       Error detection: positive = correct prediction.
                       Known vs unfamiliar (descriptive only): positive = known photo.
AURC depends only on the order of the scores, so replacing the scores by their mid-ranks leaves it unchanged.

aurc_resampled and auroc_resampled compute AURC and AUROC for many bootstrap resamples at once: each resample gives
every photo a weight, the number of times it was drawn, and the result equals aurc() or auroc() on the photos
repeated by their weights (NaN where it is undefined there)."""
import math
from dataclasses import dataclass

import numpy as np


def _arrays(scores, flags, name="errors"):
    s = np.asarray(scores, dtype=np.float64)
    f = np.asarray(flags, dtype=bool)
    if s.ndim != 1 or f.shape != s.shape:
        raise ValueError(f"scores and {name} must be 1-D and of equal length")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite numbers")
    return s, f


def coverage(n_accepted, n_total):
    """A / N; NaN when there are no photos."""
    return n_accepted / n_total if n_total else math.nan


def selective_risk(n_errors, n_accepted):
    """E / A, or NaN when nothing is accepted."""
    return n_errors / n_accepted if n_accepted else math.nan


def selective_accuracy(n_errors, n_accepted):
    """(A - E) / A, or NaN when nothing is accepted."""
    return (n_accepted - n_errors) / n_accepted if n_accepted else math.nan


def counts_at(tau, scores, errors):
    """(N, A, E) when photos with score >= tau are accepted."""
    s, e = _arrays(scores, errors)
    accepted = s >= tau
    return len(s), int(accepted.sum()), int((accepted & e).sum())


def score_groups(scores, errors):
    """(distinct scores highest first, photos per group, errors per group)."""
    s, e = _arrays(scores, errors)
    if not len(s):
        return np.empty(0), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    n_g = np.diff(np.r_[starts, len(s)])
    err_g = np.add.reduceat(e[order].astype(np.int64), starts)
    return s_sorted[starts], n_g, err_g


@dataclass(frozen=True)
class RiskCoverageCurve:
    """One point per distinct score, highest first: accepting every photo with score >= tau gives A, E."""
    tau: np.ndarray
    accepted: np.ndarray
    errors: np.ndarray
    n: int

    @property
    def coverage(self):
        return self.accepted / self.n

    @property
    def risk(self):
        return self.errors / self.accepted                 # accepted >= 1 at every point


def risk_coverage_curve(scores, errors):
    """The risk-coverage curve: (tau, A, E) for every distinct score, highest first."""
    tau, n_g, err_g = score_groups(scores, errors)
    return RiskCoverageCurve(tau=tau, accepted=np.cumsum(n_g), errors=np.cumsum(err_g), n=int(n_g.sum()))


def aurc(scores, errors):
    """Area under the risk-coverage curve, by distinct-score groups (see the module docstring); NaN when empty."""
    _, n_g, err_g = score_groups(scores, errors)
    if not len(n_g):
        return math.nan
    a, e = np.cumsum(n_g), np.cumsum(err_g)
    return float((n_g * e / a).sum() / a[-1])


def aurc_resampled(scores, errors, weights):
    """AURC of each resample (row of `weights`, one weight per photo); NaN for an empty resample.

    Groups whose photos were not drawn contribute nothing, exactly as if they were absent."""
    s, e = _arrays(scores, errors)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != len(s):
        raise ValueError("weights must be a (resamples x photos) matrix")
    if not len(s):
        return np.full(w.shape[0], math.nan)
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    w_sorted = w[:, order]
    n_g = np.add.reduceat(w_sorted, starts, axis=1)
    err_g = np.add.reduceat(w_sorted * e[order], starts, axis=1)
    a, err = np.cumsum(n_g, axis=1), np.cumsum(err_g, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(a > 0, n_g * err / a, 0.0)
        out = terms.sum(axis=1) / a[:, -1]
    out[a[:, -1] == 0] = math.nan
    return out


def mid_ranks(scores):
    """Ranks 1..n, with tied scores sharing the mean of their ranks."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]]) if n else np.empty(0, dtype=np.int64)
    ends = np.r_[starts[1:], n] if n else starts
    ranks = np.empty(n)
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return ranks


def auroc(scores, positive):
    """AUROC of `scores` for the boolean labels `positive`; ties count 1/2; NaN without both classes."""
    s, p = _arrays(scores, positive, "positive")
    n_pos = int(p.sum())
    n_neg = len(p) - n_pos
    if not n_pos or not n_neg:
        return math.nan
    r = mid_ranks(s)
    return float((r[p].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auroc_resampled(scores, positive, weights):
    """AUROC of each resample (row of `weights`, one weight per photo); ties count 1/2; NaN for a resample without
    both classes (never 0). Sum over positive-negative pairs of w_i * w_j * [s_i > s_j, 1/2 if equal], divided by
    (positive weight) * (negative weight): the AUROC of the photos repeated by their weights."""
    s, p = _arrays(scores, positive, "positive")
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != len(s):
        raise ValueError("weights must be a (resamples x photos) matrix")
    if not len(s):
        return np.full(w.shape[0], math.nan)
    order = np.argsort(s, kind="stable")                    # lowest score first
    s_sorted = s[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    w_sorted = w[:, order]
    pos_g = np.add.reduceat(w_sorted * p[order], starts, axis=1)          # positive weight per score group
    neg_g = np.add.reduceat(w_sorted * ~p[order], starts, axis=1)         # negative weight per score group
    neg_below = np.cumsum(neg_g, axis=1) - neg_g                          # negative weight at lower scores
    pos_total, neg_total = pos_g.sum(axis=1), neg_g.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (pos_g * (neg_below + 0.5 * neg_g)).sum(axis=1) / (pos_total * neg_total)
    out[(pos_total == 0) | (neg_total == 0)] = math.nan
    return out


def error_detection_auroc(scores, errors):
    """AUROC with correct predictions as positives: how well the score ranks correct above wrong."""
    _, e = _arrays(scores, errors)
    return auroc(scores, ~e)
