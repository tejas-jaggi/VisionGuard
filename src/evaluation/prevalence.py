"""Prevalence curve: all-photo coverage and selective accuracy as the share pi of unfamiliar photos varies, with
each group's behaviour at the chosen threshold held fixed.

  A_U          = (accepted grocery-unfamiliar + accepted out-of-domain) / (grocery-unfamiliar + out-of-domain photos)
  Coverage(pi) = (1 - pi) * C_K + pi * A_U
  SelAcc(pi)   = (1 - pi) * a_K / Coverage(pi)      (undefined, NaN, when Coverage(pi) = 0)

C_K is the coverage of known final photos and a_K the share of known final photos that are both accepted and
correctly classified. A_U is computed from counts. It equals q * A_G + (1 - q) * A_O, where A_G and A_O are the
acceptance rates of grocery-unfamiliar and out-of-domain photos and q is the grocery share of unfamiliar photos in
the actual final export, whenever both groups have photos. It stays defined when one group is empty (0 * NaN is
never computed). With no unfamiliar photos at all, A_U is undefined: the curve is given at pi = 0 only, and the
report says so.

pi runs over [0, 0.5] in steps of PI_STEP, and the actual share pi_hat is marked (added to the grid when it is
not on it). At (pi_hat, q_hat) the curve equals the pooled all-photo values: exactly when the counts are given as
fractions.Fraction, and up to floating-point rounding otherwise. Pointwise uncertainty bands come from a
bootstrap over physical items, stratified by group: each group's items are resampled separately, so every
resample keeps each group's number of items.

unfamiliar_acceptance and prevalence_point implement the rule from its specification; a reference version with
the same names is expected from the collection stage, and the two must agree."""
import math
from dataclasses import dataclass

import numpy as np

from evaluation import thresholds

PI_RANGE = (0.0, 0.5)
PI_STEP = 0.01


def _is_nan(x):
    return isinstance(x, float) and math.isnan(x)


def unfamiliar_acceptance(accepted_grocery, n_grocery, accepted_out_of_domain, n_out_of_domain):
    """A_U from counts; NaN when there are no unfamiliar photos."""
    n = n_grocery + n_out_of_domain
    return (accepted_grocery + accepted_out_of_domain) / n if n else math.nan


def prevalence_point(c_k, a_k, a_u, pi):
    """(Coverage(pi), SelAcc(pi)); SelAcc is NaN when Coverage(pi) = 0. At pi = 0 the unfamiliar term is left out,
    so the point is defined even when A_U is not; for pi > 0 an undefined A_U gives (NaN, NaN)."""
    if pi == 0:
        cov = c_k
    elif _is_nan(a_u):
        return math.nan, math.nan
    else:
        cov = (1 - pi) * c_k + pi * a_u
    return cov, ((1 - pi) * a_k / cov if cov != 0 else math.nan)


def pi_grid(pi_hat=None):
    """The pi values of the curve: [0, 0.5] in PI_STEP steps, plus pi_hat when given and not on the grid."""
    n = int(round((PI_RANGE[1] - PI_RANGE[0]) / PI_STEP))
    grid = [round(PI_RANGE[0] + i * PI_STEP, 10) for i in range(n + 1)]
    if pi_hat is not None and not _is_nan(pi_hat) and pi_hat not in grid:
        grid = sorted(grid + [pi_hat])
    return grid


def prevalence_curve(c_k, a_k, a_u, pis):
    """[(pi, Coverage(pi), SelAcc(pi))] for each pi in `pis`; only pi = 0 when A_U is undefined."""
    return [(pi, *prevalence_point(c_k, a_k, a_u, pi)) for pi in pis if pi == 0 or not _is_nan(a_u)]


@dataclass(frozen=True)
class GroupCounts:
    """Final-photo counts at one threshold: what the curve is built from."""
    known: int
    known_accepted: int
    known_accepted_correct: int
    grocery: int
    grocery_accepted: int
    out_of_domain: int
    out_of_domain_accepted: int

    @property
    def unfamiliar(self):
        return self.grocery + self.out_of_domain

    @property
    def unfamiliar_accepted(self):
        return self.grocery_accepted + self.out_of_domain_accepted

    @property
    def c_k(self):
        return self.known_accepted / self.known if self.known else math.nan

    @property
    def a_k(self):
        return self.known_accepted_correct / self.known if self.known else math.nan

    @property
    def a_u(self):
        return unfamiliar_acceptance(self.grocery_accepted, self.grocery, self.out_of_domain_accepted,
                                     self.out_of_domain)

    @property
    def pi_hat(self):
        total = self.known + self.unfamiliar
        return self.unfamiliar / total if total else math.nan

    @property
    def q_hat(self):
        return self.grocery / self.unfamiliar if self.unfamiliar else math.nan


def group_counts(final, tau, cid):
    """GroupCounts of the final photos (a SplitData) when configuration `cid` accepts scores >= tau."""
    accepted = thresholds.apply_threshold(tau, final.scores[cid])
    strata, wrong = final.strata, final.wrong

    def count(stratum, mask=None):
        sel = strata == stratum
        return int((sel if mask is None else sel & mask).sum())

    return GroupCounts(known=count("known"), known_accepted=count("known", accepted),
                       known_accepted_correct=count("known", accepted & ~wrong),
                       grocery=count("grocery_unfamiliar"), grocery_accepted=count("grocery_unfamiliar", accepted),
                       out_of_domain=count("out_of_domain"), out_of_domain_accepted=count("out_of_domain", accepted))


@dataclass(frozen=True)
class Bands:
    """Pointwise percentile bands at each pi, for one method configuration."""
    pis: tuple
    coverage_low: np.ndarray
    coverage_high: np.ndarray
    accuracy_low: np.ndarray
    accuracy_high: np.ndarray
    undefined_accuracy: np.ndarray      # resamples in which SelAcc(pi) is undefined (coverage 0), per pi


def bootstrap_bands(final, records, pis, n_resamples, level, seed):
    """Bands for every configuration in `records` (method_config_id -> ThresholdRecord), from one stratified item
    bootstrap of the final photos shared by all configurations. pi values above 0 are dropped when the final
    photos include no unfamiliar photo."""
    if n_resamples < 1 or not 0.0 < level < 1.0:
        raise ValueError("n_resamples must be >= 1 and level in (0, 1)")
    rng = np.random.default_rng(seed)
    strata, items, wrong = final.strata, final.items.astype(str), final.wrong
    weights = np.zeros((n_resamples, len(final)))
    for stratum in ("known", "grocery_unfamiliar", "out_of_domain"):          # fixed order: reproducible draws
        idx = np.flatnonzero(strata == stratum)
        if not len(idx):
            continue
        ids, of_photo = np.unique(items[idx], return_inverse=True)
        draws = rng.integers(0, len(ids), size=(n_resamples, len(ids)))
        counts = np.zeros((n_resamples, len(ids)))
        np.add.at(counts, (np.repeat(np.arange(n_resamples), len(ids)), draws.ravel()), 1)
        weights[:, idx] = counts[:, of_photo]
    known, unfamiliar = strata == "known", (strata == "grocery_unfamiliar") | (strata == "out_of_domain")
    pis = [pi for pi in pis if pi == 0 or unfamiliar.any()]
    n_k, n_u = weights[:, known].sum(axis=1), weights[:, unfamiliar].sum(axis=1)
    lo_q, hi_q = 100.0 * (1.0 - level) / 2.0, 100.0 * (1.0 + level) / 2.0
    out = {}
    for cid, rec in records.items():
        acc = thresholds.apply_threshold(rec.tau, final.scores[cid])
        with np.errstate(divide="ignore", invalid="ignore"):
            c_k = weights[:, known & acc].sum(axis=1) / n_k
            a_k = weights[:, known & acc & ~wrong].sum(axis=1) / n_k
            a_u = weights[:, unfamiliar & acc].sum(axis=1) / n_u
        cov = np.empty((n_resamples, len(pis)))
        sel = np.empty((n_resamples, len(pis)))
        for j, pi in enumerate(pis):
            cov[:, j] = c_k if pi == 0 else (1 - pi) * c_k + pi * a_u
            with np.errstate(divide="ignore", invalid="ignore"):
                sel[:, j] = np.where(cov[:, j] != 0, (1 - pi) * a_k / cov[:, j], np.nan)
        undefined = np.isnan(sel).sum(axis=0)
        with np.errstate(all="ignore"):
            out[cid] = Bands(pis=tuple(pis), coverage_low=np.percentile(cov, lo_q, axis=0),
                             coverage_high=np.percentile(cov, hi_q, axis=0),
                             accuracy_low=_nanpercentile(sel, lo_q), accuracy_high=_nanpercentile(sel, hi_q),
                             undefined_accuracy=undefined)
    return out


def _nanpercentile(x, q):
    """Column percentiles ignoring NaN; NaN for a column with no defined value."""
    out = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        col = x[:, j][~np.isnan(x[:, j])]
        if len(col):
            out[j] = np.percentile(col, q)
    return out
