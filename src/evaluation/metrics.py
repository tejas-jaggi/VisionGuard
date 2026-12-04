"""Selective-prediction metrics. A photo is accepted when its score >= tau; an error is an accepted photo whose
classifier prediction is wrong. N = photos, A = accepted photos, E = accepted errors.

  coverage             A / N
  selective risk       E / A; undefined (NaN) when A = 0, never 0. Selective accuracy = 1 - risk
  risk-coverage curve  (tau, coverage, risk) at every distinct score, highest score first; photos with equal
                       scores are accepted together
  AURC                 sum over distinct-score groups g, highest score first, of (n_g / N) * (E_g / A_g), where
                       A_g and E_g count accepted photos and errors cumulatively up to and including group g.
                       Hand check: scores [0.9, 0.9, 0.8, 0.7] with errors [no, yes, no, yes] give 0.4583
  AUROC                probability that a random positive scores above a random negative, ties counting 1/2;
                       undefined (NaN) unless both classes are present.
                       Error detection: positive = correct prediction.
                       Known vs unfamiliar (descriptive only): positive = known photo.
AURC depends only on the order of the scores, so replacing the scores by their mid-ranks leaves it unchanged."""


def coverage(n_accepted, n_total):
    """A / N."""
    raise NotImplementedError("not implemented yet")


def selective_risk(n_errors, n_accepted):
    """E / A, or NaN when nothing is accepted."""
    raise NotImplementedError("not implemented yet")


def risk_coverage_curve(scores, errors):
    """(tau, coverage, risk) for every distinct score, highest first."""
    raise NotImplementedError("not implemented yet")


def aurc(scores, errors):
    """Area under the risk-coverage curve, by distinct-score groups (see the module docstring)."""
    raise NotImplementedError("not implemented yet")


def auroc(scores, positive):
    """AUROC of `scores` for the boolean labels `positive`; ties count 1/2; NaN without both classes."""
    raise NotImplementedError("not implemented yet")


def mid_ranks(scores):
    """Ranks 1..n, with tied scores sharing the mean of their ranks."""
    raise NotImplementedError("not implemented yet")
