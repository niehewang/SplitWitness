"""One-sided, equal-local-level bands for registered module p-values.

The input risk a is PER RECIPIENT. For M recipients pass alpha / M.
All registered modules must remain in the final axis. Use 1 for missing data.

"""
from fractions import Fraction
from functools import lru_cache
from math import comb, fsum, isfinite
from operator import index

import numpy as np
from scipy.special import betainc, betaincinv, comb as binom_coeff


@lru_cache(maxsize=32)
def _kernel(n):
    j = np.arange(n)
    jump = j[None, :] - j[:, None]
    coef = binom_coeff(n - j[:, None], jump)
    return j, np.maximum(jump, 0), coef


def _crossing(t):
    """Sum disjoint first-crossing probabilities with nonnegative terms."""
    n = len(t)
    states, jump, coef = _kernel(n)
    alive = np.zeros(n)
    alive[0] = 1.
    first = []
    prev = 0.
    for i, cur in enumerate(t, 1):
        # Among the n-j remaining observations the next interval has
        # conditional mass d. Escape means at least i-j new observations.
        d = (cur - prev) / (1. - prev)
        j = states[:i]
        first.append(float(alive[:i] @ betainc(i - j, n - i + 1, d)))
        if i < n:
            # Rows are previous counts j and columns are surviving counts k<i.
            pmf = coef[:i, :i] * d ** jump[:i, :i] * (1. - d) ** (n - j)
            alive[:i] = alive[:i] @ pmf
        prev = cur
    return fsum(first)


def _exact_crossing(t):
    """Bolshev recursion on reflected order statistics in dyadic integers."""
    dyadics = [float(x).as_integer_ratio() for x in reversed(t)]
    base = max(den for _, den in dyadics)
    b = [num * (base // den) for num, den in dyadics]
    good = [1]
    for k in range(1, len(b) + 1):
        failed = sum(comb(k, j) * good[j] * b[j] ** (k - j)
                     for j in range(k))
        good.append(base ** k - failed)
    return Fraction(failed, base ** len(b))


@lru_cache(maxsize=128)
def _band(n, a):
    # One local event has probability c. The global optimum is in [a/n, a].
    # A tiny inward margin protects the binary64 search. Check the actual
    # rounded boundaries with an independent exact rational calculation.
    orders = np.arange(1, n + 1)
    target = a * (1. - 2. ** -40)
    lo, hi = 0., a
    for _ in range(64):
        mid = (lo + hi) * .5
        if mid == lo or mid == hi:
            break
        t = betaincinv(orders, n + 1 - orders, mid)
        if _crossing(t) <= target:
            lo = mid
        else:
            hi = mid
    t = betaincinv(orders, n + 1 - orders, lo)
    if not (0. < t[0] and t[-1] < 1. and np.all(np.diff(t) > 0.)):
        raise ArithmeticError("Could not resolve a strictly increasing band")
    if _exact_crossing(t) > min(Fraction(a), Fraction(str(a))):
        raise ArithmeticError("Exact verification rejected the rounded band")
    t.flags.writeable = False
    return t


def envelope(n, a):
    """Return n ascending beta quantiles for a per-recipient risk 0 < a < 1.

    The finite-sample crossing risk of the returned floats is checked exactly.
    Calibration is cached. A copy prevents accidental mutation of that cache.
    """
    if isinstance(n, (bool, np.bool_)):
        raise TypeError("n must be an integer")
    n = index(n)
    a = float(a)
    if n < 1 or not isfinite(a) or not 0. < a < 1.:
        raise ValueError("Expected n >= 1 and 0 < a < 1")
    return _band(n, a).copy()


def count(p, a):
    """Simultaneous lower count for each row of p, removing the final axis.

    Non-module axes are independent *computations*. The caller must allocate
    the desired family risk across all recipients and all examined releases.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim == 0 or p.shape[-1] == 0:
        raise ValueError("Expected a nonempty final axis of registered modules")
    if not np.all((p >= 0.) & (p <= 1.)):
        raise ValueError("All p-values must be finite and in [0, 1]")
    n = p.shape[-1]
    t = envelope(n, a)
    # At sorted value p_(k), j counts the thresholds strictly below it.
    # The earliest eligible order is j+1, giving k-j. Ties are inclusive.
    j = np.searchsorted(t, np.sort(p, axis=-1), side="left")
    best = (np.arange(1, n + 1) - j).max(axis=-1)
    return np.asarray(np.maximum(0, best), dtype=np.intp)
