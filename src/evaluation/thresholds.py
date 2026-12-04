"""Threshold selection on development photos, and its single application to final photos.

A photo is accepted when its score >= tau. For each method configuration, tau is chosen on team_dev photos with
label_kind=known only; team_final rows are never passed to select_threshold. With N photos, A accepted photos
and E accepted errors:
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


def select_threshold(method, method_config_id, dev_scores, dev_errors):
    """Choose tau from known team_dev photos only and return its ThresholdRecord."""
    raise NotImplementedError("not implemented yet")


def apply_threshold(tau, scores):
    """Boolean mask of accepted photos: score >= tau."""
    raise NotImplementedError("not implemented yet")


def matched_coverage_threshold(final_known_scores):
    """(tau, coverage achieved): the highest tau with coverage >= 80% on known final photos."""
    raise NotImplementedError("not implemented yet")
