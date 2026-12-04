"""Figures for the results package, each saved as one image file in the evaluation run folder under its name in
reporting.RESULT_FILES:
  fig_risk_coverage_known.png      risk-coverage curves on known final photos, one per method configuration
  fig_prevalence_sensitivity.png   the prevalence curve with its pointwise bands and the actual share marked; its
                                   caption carries reporting.PREVALENCE_CAPTION_NOTE

The plotting library is imported inside these functions; it still has to be approved and added to
requirements.txt, so the rest of the stage runs without it."""


def risk_coverage_figure(curves, path):
    """Plot one risk-coverage curve per method configuration and save it to `path`."""
    raise NotImplementedError("not implemented yet")


def prevalence_figure(curve, bands, pi_hat, path):
    """Plot the prevalence curve, its bands and the actual share pi_hat, and save it to `path`."""
    raise NotImplementedError("not implemented yet")
