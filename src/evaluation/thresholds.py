"""Threshold selection on development photos, and its single application to final photos.

A photo is accepted when its score >= tau. For each method configuration, tau is chosen on team_dev photos with
label_kind=known only; choose_thresholds reads nothing but the development photos. With N photos, A accepted
photos and E accepted errors:
  candidates  the distinct development scores, plus +inf (accept none)
  coverage    >= 80%  <=>  5*A >= 4*N
  risk        <= 5%   <=>  A > 0 and 20*E <= A
  main        the highest candidate that passes both tests
  fallback 1  otherwise, the lowest candidate with A > 0 and 20*E <= A
  fallback 2  otherwise, +inf: accept none
Only these integer tests are used, never floating-point percentages. ">=" accepts a whole tie group; ties are
never split. The record keeps tau, N, A, E and the branch taken.

The chosen tau is applied once, unchanged, to team_final. With no acceptances, coverage is 0 and risk is
undefined (NaN), never 0.

matched_coverage_threshold is a secondary analytical comparison, not a deployable threshold: the highest tau
whose coverage of known final photos is >= 80%, with the same tie rule; the coverage achieved is reported."""
import math
from dataclasses import dataclass

import numpy as np

from evaluation import metrics

COVERAGE_TARGET = (4, 5)      # coverage >= 4/5   <=>  5*A >= 4*N
RISK_TARGET = (1, 20)         # risk <= 1/20      <=>  A > 0 and 20*E <= A
ACCEPT_NONE = math.inf
BRANCHES = ("main", "fallback_1", "fallback_2_accept_none")


@dataclass(frozen=True)
class ThresholdRecord:
    """The development-set decision for one method configuration."""
    method: str
    method_config_id: str
    tau: float              # ACCEPT_NONE accepts nothing
    n: int                  # N: known team_dev photos
    accepted: int           # A
    errors: int             # E: accepted photos whose prediction is wrong
    branch: str             # one of BRANCHES


def coverage_ok(accepted, n):
    """coverage >= 80%, as the integer test 5*A >= 4*N."""
    num, den = COVERAGE_TARGET
    return den * accepted >= num * n


def risk_ok(errors, accepted):
    """risk <= 5%, as the integer test A > 0 and 20*E <= A."""
    num, den = RISK_TARGET
    return accepted > 0 and den * errors <= num * accepted


def select_threshold(method, method_config_id, dev_scores, dev_errors):
    """Choose tau from known team_dev photos only and return its ThresholdRecord."""
    tau, n_g, err_g = metrics.score_groups(dev_scores, dev_errors)
    n = int(n_g.sum())
    if n == 0:
        raise ValueError(f"{method_config_id}: no known development photos, so no threshold can be chosen")
    accepted, errors = np.cumsum(n_g).tolist(), np.cumsum(err_g).tolist()       # python ints: exact tests
    candidates = list(zip(tau.tolist(), accepted, errors))                     # highest tau first
    main = [c for c in candidates if coverage_ok(c[1], n) and risk_ok(c[2], c[1])]
    if main:
        (t, a, e), branch = main[0], "main"
    else:
        safe = [c for c in candidates if risk_ok(c[2], c[1])]
        if safe:
            (t, a, e), branch = safe[-1], "fallback_1"
        else:
            (t, a, e), branch = (ACCEPT_NONE, 0, 0), "fallback_2_accept_none"
    return ThresholdRecord(method=method, method_config_id=method_config_id, tau=float(t), n=n,
                           accepted=int(a), errors=int(e), branch=branch)


def choose_thresholds(data):
    """One ThresholdRecord per method configuration, from data.dev's known photos only. data.final is never
    touched, so final photos cannot influence any threshold."""
    dev = data.dev.only("known")
    return {cid: select_threshold(method, cid, dev.scores[cid], dev.wrong) for cid, method in data.configs.items()}


def apply_threshold(tau, scores):
    """Boolean mask of accepted photos: score >= tau."""
    return np.asarray(scores, dtype=np.float64) >= tau


@dataclass(frozen=True)
class MatchedCoverage:
    """The matched-coverage cut-off on known final photos, and the coverage it achieves (A of N)."""
    tau: float
    n: int
    accepted: int
    errors: int


def matched_coverage_threshold(final_known_scores, final_known_errors):
    """The highest tau with coverage >= 80% on known final photos (ties accepted whole), with its counts."""
    tau, n_g, err_g = metrics.score_groups(final_known_scores, final_known_errors)
    n = int(n_g.sum())
    if n == 0:
        raise ValueError("no known final photos")
    for t, a, e in zip(tau.tolist(), np.cumsum(n_g).tolist(), np.cumsum(err_g).tolist()):
        if coverage_ok(a, n):
            return MatchedCoverage(tau=float(t), n=n, accepted=int(a), errors=int(e))
    raise AssertionError("unreachable: the lowest score accepts every photo")
