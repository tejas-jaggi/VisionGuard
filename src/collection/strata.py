"""Unfamiliar-item reporting strata: grocery-unfamiliar vs out-of-domain (decision register A-19, A-26).

Contract 3 is unchanged: an unfamiliar photo's true_label stays UNF:<code>. Which stratum a code belongs to
comes from configs/collection/allowed_values.json:

    unfamiliar_codes_grocery         codes of grocery-unfamiliar types
    unfamiliar_codes_out_of_domain   codes of out-of-domain (non-grocery) types

Rules: unfamiliar_codes and both stratum lists are lists of 4-letter upper-case codes (the item-id code
pattern); the two stratum lists share no code, and together they equal unfamiliar_codes (the list the
contract-3 validator reads). A missing stratum key counts as an empty list. Downstream reporting maps a
UNF:<code> label to its stratum with stratum_of().

unfamiliar_acceptance() and prevalence_point() implement the prevalence-curve inputs of decision A-19 from
photo counts, so that an empty stratum never produces 0/0 (see their docstrings)."""
import re
from fractions import Fraction

CODE_RE = re.compile(r"^[A-Z]{4}$")
GROCERY = "grocery_unfamiliar"
OUT_OF_DOMAIN = "out_of_domain"
KEYS = {GROCERY: "unfamiliar_codes_grocery", OUT_OF_DOMAIN: "unfamiliar_codes_out_of_domain"}
UNF_PREFIX = "UNF:"


def _code_list_problem(name, codes):
    if not isinstance(codes, list) or not all(isinstance(c, str) for c in codes):
        return f"{name} must be a list of codes (got {type(codes).__name__})"
    bad = [c for c in codes if not CODE_RE.match(c)]
    if bad:
        return f"{name} has codes that are not 4 upper-case letters: {bad}"
    return None


def strata_problems(allowed):
    """Return a list of human-readable problems with the unfamiliar code lists in an allowed_values dict.
    Never raises, whatever the types in the config."""
    if not isinstance(allowed, dict):
        return ["allowed_values must be a JSON object"]
    problems = []
    unf = allowed.get("unfamiliar_codes", [])
    lists = {s: allowed.get(k, []) for s, k in KEYS.items()}
    for name, codes in [("unfamiliar_codes", unf)] + [(KEYS[s], c) for s, c in lists.items()]:
        prob = _code_list_problem(name, codes)
        if prob:
            problems.append(prob)
    if problems:
        return problems
    if len(set(unf)) != len(unf):
        problems.append(f"unfamiliar_codes lists {sorted({c for c in unf if unf.count(c) > 1})} more than once")
    for s, codes in lists.items():
        dup = sorted({c for c in codes if codes.count(c) > 1})
        if dup:
            problems.append(f"{KEYS[s]} lists {dup} more than once")
    both = sorted(set(lists[GROCERY]) & set(lists[OUT_OF_DOMAIN]))
    if both:
        problems.append(f"codes {both} are in both {KEYS[GROCERY]} and {KEYS[OUT_OF_DOMAIN]}")
    union, unf = set(lists[GROCERY]) | set(lists[OUT_OF_DOMAIN]), set(unf)
    if union - unf:
        problems.append(f"codes {sorted(union - unf)} have a stratum but are not in unfamiliar_codes")
    if unf - union:
        problems.append(f"unfamiliar codes {sorted(unf - union)} have no stratum "
                        f"(add each to {KEYS[GROCERY]} or {KEYS[OUT_OF_DOMAIN]})")
    return problems


def unfamiliar_strata(allowed):
    """Map each unfamiliar code to GROCERY or OUT_OF_DOMAIN. Raises ValueError if the config is inconsistent."""
    problems = strata_problems(allowed)
    if problems:
        raise ValueError("; ".join(problems))
    return {c: s for s, k in KEYS.items() for c in allowed.get(k, [])}


def stratum_of(true_label, strata):
    """Stratum of an unfamiliar true_label (UNF:<code>). Raises ValueError for a known label or an unmapped code."""
    if not true_label.startswith(UNF_PREFIX):
        raise ValueError(f"'{true_label}' is not an unfamiliar label (UNF:<code>)")
    code = true_label[len(UNF_PREFIX):]
    if code not in strata:
        raise ValueError(f"unfamiliar code '{code}' has no configured stratum")
    return strata[code]


def unfamiliar_acceptance(accepted_grocery, n_grocery, accepted_ood, n_ood):
    """Pooled unfamiliar acceptance rate A_U and grocery share q for the A-19 prevalence curve.

    A-19 writes A_U = q*A_G + (1-q)*A_O with q = n_G / (n_G + n_O). With counts this is exactly
    (accepted_G + accepted_O) / (n_G + n_O), which stays defined when one stratum is empty: an empty stratum
    simply contributes no photos (it is never computed as 0 * (0/0)). Returns (q, A_U) as Fractions, or
    (None, None) when there are no unfamiliar photos at all, in which case the curve cannot be drawn beyond
    pi = 0 and the report must say so."""
    for name, v in (("accepted_grocery", accepted_grocery), ("n_grocery", n_grocery),
                    ("accepted_ood", accepted_ood), ("n_ood", n_ood)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise ValueError(f"{name} must be a non-negative integer count")
    if accepted_grocery > n_grocery or accepted_ood > n_ood:
        raise ValueError("accepted count larger than photo count")
    n = n_grocery + n_ood
    if n == 0:
        return None, None
    return Fraction(n_grocery, n), Fraction(accepted_grocery + accepted_ood, n)


def prevalence_point(pi, coverage_known, accurate_known, a_u):
    """Coverage(pi) and SelectiveAccuracy(pi) of A-19 for an unfamiliar share pi in [0, 0.5].

    coverage_known = C_K (known accepted / known photos); accurate_known = a_K (known accepted-and-correct /
    known photos); a_u from unfamiliar_acceptance(). SelectiveAccuracy is None (undefined) when Coverage is 0.
    a_u may be None only at pi = 0."""
    pi = Fraction(pi)
    if not 0 <= pi <= Fraction(1, 2):
        raise ValueError("pi must lie in [0, 0.5]")
    if a_u is None and pi != 0:
        raise ValueError("no unfamiliar photos: the curve is only defined at pi = 0")
    cov = (1 - pi) * Fraction(coverage_known) + (pi * Fraction(a_u) if pi else 0)
    return cov, (None if cov == 0 else (1 - pi) * Fraction(accurate_known) / cov)
