"""Figures for the results package, each saved as one PNG in the evaluation run folder under its name in
reporting.RESULT_FILES:
  fig_risk_coverage_known.png      risk-coverage curves on known final photos, one line per method configuration
  fig_prevalence_sensitivity.png   per configuration, all-photo coverage and selective accuracy against the share
                                   pi of unfamiliar photos, with pointwise bands and the actual share marked; its
                                   caption carries reporting.PREVALENCE_CAPTION_NOTE
Each figure carries the evaluation run ID and its upstream run IDs in its caption and in its PNG metadata. The
numbers behind both figures are in the results tables (table_aurc.csv, table_thresholds.csv and
table_prevalence_sensitivity.csv).

Style: one axis per panel (no second y-axis); 2-pixel lines; a fixed colour per configuration, by its position
in the run (colour-vision-deficiency checked), plus a distinct dash pattern so the lines also separate in
grayscale print; hairline grid; text in neutral inks, never in a series colour; a legend for every multi-line
panel.

matplotlib (approved and pinned in requirements.txt, 2026-12-06) is imported inside these functions, so the tables
and the rest of the stage still run without it."""
from evaluation.reporting import BAND_LABEL                         # noqa: E402  (no matplotlib needed)

SERIES_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600",       # fixed order, never cycled
                  "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
DASHES = ("solid", (0, (6, 3)), (0, (6, 2, 1.5, 2)), (0, (1.5, 2)))
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DPI = 200


def _style(ax):
    ax.set_facecolor("#ffffff")
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="solid")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def _series(i):
    if i >= len(SERIES_COLOURS):
        raise ValueError(f"at most {len(SERIES_COLOURS)} configurations per figure")
    return {"color": SERIES_COLOURS[i], "linestyle": DASHES[i % len(DASHES)], "linewidth": 2.0,
            "solid_capstyle": "round", "dash_capstyle": "round"}


def _save(fig, path, title, provenance):
    fig.savefig(path, dpi=DPI, facecolor="#ffffff",
                metadata={"Title": title, "Description": provenance, "Software": "matplotlib"})


def _footer(fig, lines):
    fig.text(0.01, 0.01, "\n".join(lines), ha="left", va="bottom", fontsize=7.5, color=INK_SECONDARY, wrap=True)


def risk_coverage_figure(curves, path, provenance):
    """One risk-coverage curve per method configuration (curves: method_config_id -> RiskCoverageCurve)."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8.4, 5.0))
    ax = fig.add_axes((0.09, 0.20, 0.58, 0.70))
    _style(ax)
    for i, (cid, c) in enumerate(curves.items()):
        ax.plot(c.coverage, c.risk, label=cid, **_series(i))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("coverage (share of known final photos accepted)")
    ax.set_ylabel("selective risk (errors among accepted)")
    fig.text(0.09, 0.95, "Risk–coverage on known final photos", fontsize=11, color=INK, ha="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8.5, labelcolor=INK,
              handlelength=3.2)
    _footer(fig, ["Lower is better. Photos with equal scores are accepted together.", provenance])
    _save(fig, path, "Risk-coverage on known final photos", provenance)


def prevalence_figure(curves, bands, pi_hat, path, provenance, note):
    """Per configuration (columns): coverage and selective accuracy (rows) against pi, with bands; pi_hat marked.

    curves: method_config_id -> [(pi, coverage, selective accuracy)]; bands: method_config_id -> prevalence.Bands."""
    from matplotlib.figure import Figure
    cids = list(curves)
    fig = Figure(figsize=(3.0 * len(cids) + 0.8, 6.2))
    axes = fig.subplots(2, len(cids), sharex=True, sharey="row", squeeze=False,
                        gridspec_kw={"left": 0.07, "right": 0.98, "top": 0.86, "bottom": 0.22, "hspace": 0.12,
                                     "wspace": 0.16})
    for j, cid in enumerate(cids):
        pts, b = curves[cid], bands[cid]
        pis = [p for p, _, _ in pts]
        style = _series(j)
        for row, (values, low, high, label) in enumerate(((
                [c for _, c, _ in pts], b.coverage_low, b.coverage_high, "all-photo coverage"),
                ([a for _, _, a in pts], b.accuracy_low, b.accuracy_high, "selective accuracy"))):
            ax = axes[row][j]
            _style(ax)
            ax.fill_between(b.pis, low, high, color=style["color"], alpha=0.12, linewidth=0)
            ax.plot(pis, values, marker="o" if len(pis) == 1 else None, markersize=4, **style)
            if pi_hat is not None and pi_hat == pi_hat:
                ax.axvline(pi_hat, color=INK_SECONDARY, linewidth=1.0, linestyle=(0, (2, 2)))
            if j == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        axes[0][j].set_title(cid, fontsize=9, color=INK)
    for ax in axes[0]:
        ax.set_ylim(0, 1.0)
    for ax in axes[1]:
        ax.set_ylim(0, 1.0)
        ax.set_xlim(0, 0.5)
    fig.text(0.525, 0.135, "share of unfamiliar photos, π", ha="center", fontsize=10, color=INK_SECONDARY)
    fig.text(0.07, 0.95, "Prevalence sensitivity: all final photos as the unfamiliar share π varies",
             fontsize=11, color=INK, ha="left")
    marker = "" if pi_hat is None or pi_hat != pi_hat else f"Dotted line: actual share π̂ = {pi_hat:.3f}. "
    _footer(fig, [f"{marker}Shaded: bootstrap band ({BAND_LABEL}). {note[0].upper() + note[1:]}.", provenance])
    _save(fig, path, "Prevalence sensitivity", provenance)
