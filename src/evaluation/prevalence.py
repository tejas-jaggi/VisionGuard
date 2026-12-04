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

pi runs over [0, 0.5], and the actual share pi_hat is marked. At (pi_hat, q_hat) the curve equals the pooled
all-photo values exactly. Pointwise uncertainty bands come from a bootstrap over physical items, stratified by
group.

unfamiliar_acceptance and prevalence_point mirror the collection stage's reference functions of the same names;
once those exist, use them or keep these consistent with them."""

PI_RANGE = (0.0, 0.5)


def unfamiliar_acceptance(accepted_grocery, n_grocery, accepted_out_of_domain, n_out_of_domain):
    """A_U from counts; NaN when there are no unfamiliar photos."""
    raise NotImplementedError("not implemented yet")


def prevalence_point(c_k, a_k, a_u, pi):
    """(Coverage(pi), SelAcc(pi)); SelAcc is NaN when Coverage(pi) = 0."""
    raise NotImplementedError("not implemented yet")


def prevalence_curve(c_k, a_k, a_u, pis):
    """prevalence_point for each pi in `pis`; only pi = 0 when A_U is undefined."""
    raise NotImplementedError("not implemented yet")


def bootstrap_bands(data, records, pis, n_resamples, level, seed):
    """Pointwise bands for the curve from a bootstrap over physical items, stratified by group."""
    raise NotImplementedError("not implemented yet")
