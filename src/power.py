"""Single-rank power for a positive LoRA mark under independent interference.

No experiment, data access or model imports.
q is the *effective* projected rank and alpha is the per-cap tail probability.
All weight norms are in the same units. Defaults assume ||D||_F = 1.
"""
from functools import lru_cache
from math import ceil, cosh, exp, log, pi, sqrt
from operator import index
from typing import NamedTuple

import numpy as np
from scipy.integrate import quad
from scipy.special import beta, betainc, betaincc, betaincinv, betaln, roots_legendre


class PowerReport(NamedTuple):
    power: np.ndarray
    quad_error: np.ndarray      # analytic truncation bound if analytic is True
    gate_bound: np.ndarray      # mass of possible omitted floor corrections
    refine_gap: np.ndarray      # |N versus N + 32| for the angular integral
    analytic: np.ndarray        # False for scalar QUADPACK fallback
    nodes: np.ndarray           # nodes per interval, 0 for closed forms/fallback


def _critical_pair(h, alpha):
    """Retain sin^2 directly so that a cap near zero angle remains resolved."""
    h = index(h)
    if h < 2 or not 0. < alpha < .5:
        raise ValueError("Need dimension >= 2 and 0 < alpha < 1/2")
    g2 = float(betaincinv(.5 * (h - 1), .5, 2. * alpha))
    x = sqrt(1. - g2)
    if not 0. < x < 1.:
        raise ArithmeticError("Unresolved spherical-cap threshold")
    return x, g2


def critical_cosine(h, alpha):
    """Solve P_0(cos >= x) = alpha in an h-dimensional real sphere."""
    return _critical_pair(h, alpha)[0]


def _tail(t, h):
    t = np.clip(t, -1., 1.)
    mass = .5 * betainc(.5 * (h - 1), .5, (1. - t) * (1. + t))
    return np.where(t >= 0., mass, 1. - mass)


def _upper_beta(z, a, b):
    """Bound I_z(a,b) by integrating x^(a-1) times max(1,(1-z)^(b-1))."""
    z = np.asarray(z, float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        exponent = a * np.log(z) - log(a) - betaln(a, b)
        if b < 1.:
            exponent = exponent + (b-1.) * np.log1p(-z)
    # Avoid reporting a positive but underflowing analytical bound as zero.
    return np.exp(np.clip(exponent, -700., 0.))


def _check(delta, signal, floor, key_floor):
    if (not np.all(np.isfinite(delta) & (delta >= 0.))
            or not np.all(np.isfinite(signal) & (signal >= 0.))
            or not 0. <= floor < np.inf or not 0. <= key_floor <= 1.):
        raise ValueError("Finite nonnegative norms and floors are required")


def conditional_power(energy, delta, signal, h, alpha, *,
                      floor=1e-8, key_floor=1e-15):
    """Exact angular law given retained key energy, including both detector gates.

    delta = ||B||_F, signal = lambda*gamma, h = r*(m-r-q).
    Arrays for energy, delta and signal broadcast. The input h is scalar.
    """
    e, b, mu = np.broadcast_arrays(*(np.asarray(v, dtype=float)
                                    for v in (energy, delta, signal)))
    _check(b, mu, floor, key_floor)
    if not np.all((0. <= e) & (e <= 1.)):
        raise ValueError("Energy must be in [0, 1]")
    x, g20 = _critical_pair(h, alpha)
    a = mu * np.sqrt(e)
    # The detector divides by sqrt(max(E, key_floor)).
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        effective = x * np.sqrt(np.maximum(e, key_floor) / e)
    threshold = np.where(e > 0., np.minimum(1., effective), 1.)
    g2 = np.where(e >= key_floor, g20, (1. - threshold) * (1. + threshold))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = np.divide(a, b, out=np.zeros_like(a), where=b > 0.)
        # On the partial-amplitude branch |a-b|<floor<a+b, use the
        # factored numerator in 1+t_floor to avoid cancellation near t=-1.
        gap = np.abs(a - b)
        v = -1. + .5 * ((floor - gap) / np.maximum(a, b)) * (
            (floor + gap) / np.minimum(a, b))
        v = np.where(a + b <= floor, 1., np.where(gap >= floor, -1., v))
        # With b>0 the boundary has measure zero unless a=0 (constant norm).
        v = np.where(a == 0., np.where(b > floor, -1., 1.), v)
        certain = u * np.sqrt(g2) >= 1.
        uu = np.where(certain | (threshold >= 1.), 0., u)
        root = threshold * np.sqrt(np.maximum(0., 1. - g2 * uu**2))
    center = -g2 * uu
    plus, minus = center + root, center - root
    right = _tail(np.maximum(v, plus), h)
    left = np.maximum(0., _tail(-minus, h) - _tail(-v, h))
    p = np.where(certain, _tail(v, h), right + (u > 1.) * left)
    p = np.where((e > 0.) & (threshold < 1.), p, 0.)
    pure = (a > floor) & (e > 0.) & (e >= key_floor * x*x)
    return np.asarray(np.clip(np.where(b == 0., pure, p), 0., 1.))


@lru_cache(maxsize=24)
def _rule(n):
    nodes, weights = roots_legendre(n)
    return (nodes + 1.) * .5, weights * .5


def _order(h, removed, atol):
    """Uniform Bernstein-ellipse bound for the two angular intervals."""
    rho = 1.25
    dist = pi * (rho - 1. / rho) / 8.
    z = dist * cosh(dist)
    degree = (h + removed)//2 - 1
    log_m = ((h-2)*log(cosh(dist)) + degree*log(1. + 4.*z + 2.*z*z)
             - log(beta(.5, (h-1)*.5)))
    base = log(4.*pi / (rho-1.)) + log_m
    # Two extra nodes give slack in the floating evaluation of the bound.
    n = max(16, ceil(.5 * (1. + (base - log(atol))/log(rho))) + 2)
    return n, exp(base - (2*n-1)*log(rho))


def _angular(ratio, h, removed, alpha, x, n):
    """Integrate in omega, where ratio=signal*sqrt(1-x^2)/delta."""
    s, w = _rule(n)
    theta = np.arctan2(sqrt(_critical_pair(h, alpha)[1]), x)
    cut = np.arcsin(np.minimum(1., ratio))
    integral = np.zeros_like(ratio)
    # The second arc is present when the near-antipodal lobe can pass.
    for other in (False, True):
        length = cut - (theta if other else 0.)
        keep = length > 0.
        if not np.any(keep):
            continue
        y = length[keep, None] * s
        sa, sb = np.sin(y), np.sin(y + theta)
        den, weight = (sb, sa) if other else (sa, sb)
        min_e = np.minimum(1., den / ratio[keep, None])**2
        sf = betaincc(.5*h, .5*removed, min_e)
        integral[keep] += length[keep] * np.sum(w * weight**(h-2) * sf, axis=1)
    integral /= beta(.5, .5*(h-1))
    return np.clip(alpha + integral, alpha, 1.)


def reference_power(delta, signal, r, m, q, alpha, *,
                    floor=1e-8, key_floor=1e-15, atol=1e-11):
    """Slow scalar integration of conditional_power over the beta quantile.

    The second output is a QUADPACK error estimate, not a numerical proof.
    This calculation uses a different variable and an independent event split.
    """
    r, m, q = map(index, (r, m, q))
    if r < 1 or q < 0:
        raise ValueError("Invalid rank")
    b, mu = float(delta), float(signal)
    _check(np.asarray(b), np.asarray(mu), floor, key_floor)
    h, removed = r * (m - r - q), r * q
    x, g2 = _critical_pair(h, alpha)
    if q == 0:
        return float(conditional_power(1., b, mu, h, alpha, floor=floor,
                                       key_floor=key_floor)), 0.
    points = [key_floor, key_floor*x*x]
    if mu > 0.:
        g = sqrt(g2)
        cuts = [b, b/g, abs(b-floor), b+floor]
        if b >= g*floor:
            cross = sqrt(max(0., (b-g*floor)*(b+g*floor)))
            cuts += [x*floor + cross, x*floor - cross]
        points += [(v/mu)**2 for v in cuts if 0. < v < mu]
    points = np.unique(betainc(h*.5, removed*.5, points))
    def f(v):
        e = betaincinv(.5*h, .5*removed, v)
        return float(conditional_power(e, b, mu, h, alpha, floor=floor,
                                       key_floor=key_floor))
    return quad(f, 0., 1., points=points, epsabs=atol, epsrel=atol, limit=320)


def single_power(delta, signal, r, m, q, alpha, *, floor=1e-8,
                 key_floor=1e-15, atol=1e-11, report=False):
    """Unconditional power on a broadcast array of signal, delta and effective q.

    r and m are rank and INPUT width, respectively. alpha is scalar and already
    corrected for the cap scan when appropriate. The output has the broadcast
    shape, including shape () for scalar inputs. report=True returns PowerReport.
    The fast path covers even retained and removed dimensions with small gate
    bounds. Otherwise use the floor-aware scalar integral and flag that entry.
    """
    r, m = index(r), index(m)
    if r < 1 or not 0. < atol < 1.:
        raise ValueError("Need rank >= 1 and 0 < atol < 1")
    b, mu, ranks = np.broadcast_arrays(np.asarray(delta, float),
                                        np.asarray(signal, float), np.asarray(q))
    _check(b, mu, floor, key_floor)
    if ranks.dtype.kind not in "iu" or not np.all((ranks >= 0) & (ranks < m-r)):
        raise ValueError("q must be an integer effective rank in [0, m-r)")
    shape = b.shape
    b, mu, ranks = b.ravel(), mu.ravel(), ranks.ravel()
    result, quad_err, gate, gap = np.zeros((4, b.size))
    analytic = np.ones(b.shape, bool)
    node_count = np.zeros(b.shape, int)
    for raw_q in np.unique(ranks):
        qq = int(raw_q)
        h, removed = r*(m-r-qq), r*qq
        x, g2 = _critical_pair(h, alpha)
        rows = np.flatnonzero(ranks == qq)
        if qq == 0:
            result[rows] = conditional_power(1., b[rows], mu[rows], h, alpha,
                                             floor=floor, key_floor=key_floor)
            continue
        aa, bb = .5*h, .5*removed
        # With B=0 the magnitude and the key floor reduce to one beta tail.
        direct = rows[(b[rows] == 0.) & (mu[rows] > floor)]
        lower = np.maximum(key_floor*x*x, (floor/mu[direct])**2)
        result[direct] = betaincc(aa, bb, lower)
        rows = rows[(b[rows] > 0.) & (mu[rows] + b[rows] > floor)]
        if not len(rows):
            continue
        # Amplitude exclusion requires both a small projected norm and an
        # almost antipodal direction if the interference exceeds the floor.
        b1, mu1 = b[rows], mu[rows]
        with np.errstate(divide="ignore", over="ignore"):
            radius = np.minimum(1., (b1+floor) / mu1)
            sine = np.minimum(1., floor / b1)
        bound_e = _upper_beta(radius**2, aa, bb)
        bound_t = np.where(floor < b1, .5*_upper_beta(sine**2, aa-.5, .5), 1.)
        energy_tail = _upper_beta(key_floor, aa, bb) if key_floor else 0.
        # A zero signal above the gate has constant magnitude b.
        gate[rows] = np.minimum(1., energy_tail + np.where(
            (mu1 == 0.) | (floor == 0.), 0., np.minimum(bound_e, bound_t)))
        fallback = (gate[rows] > .5*atol) | ((h % 2 != 0) or (removed % 2 != 0))
        for j in rows[fallback]:
            result[j], quad_err[j] = reference_power(
                b[j], mu[j], r, m, qq, alpha, floor=floor,
                key_floor=key_floor, atol=atol)
            gate[j] = 0.
            analytic[j] = False
        rows = rows[~fallback]
        result[rows] = alpha
        rows = rows[mu[rows] > 0.]
        if not len(rows):
            continue
        n, trunc = _order(h, removed, .5*atol)
        node_count[rows], quad_err[rows] = n, trunc
        for start in range(0, len(rows), 512):
            ids = rows[start:start+512]
            with np.errstate(over="ignore"):
                ratio = mu[ids] / b[ids] * sqrt(g2)
            result[ids] = _angular(ratio, h, removed, alpha, x, n)
            if report:
                finer = _angular(ratio, h, removed, alpha, x, n+32)
                gap[ids] = np.abs(finer - result[ids])
    if not np.all(np.isfinite(result)):
        raise ArithmeticError("Non-finite angular integral")
    if report:
        return PowerReport(*(v.reshape(shape) for v in
                             (result, quad_err, gate, gap, analytic, node_count)))
    return result.reshape(shape)


def selftest():
    """Deterministic scalar identities and arithmetic fixtures, without a grid."""
    from scipy.stats import t as student
    if __package__:
        from .mark import cap
    else:
        from mark import cap
    max_cap = 0.
    for h in (2, 3, 10, 192, 224, 256):
        for alpha in (.2, .01/512, .01/4096):
            x = critical_cosine(h, alpha)
            reference = student.sf(x * sqrt((h-1)/(1.-x*x)), h-1)
            if h == 2:
                # In dimension 2 the inverse tail is cos(pi*alpha). For
                # tiny alpha it is so close to 1 that one ulp in x can
                # move the recomputed tail by more than 1e-12.
                assert abs(x - np.cos(pi*alpha)) <= np.spacing(x)
                assert cap(np.nextafter(x, 1.), h) <= alpha + 1e-15
                assert cap(np.nextafter(x, 0.), h) >= alpha - 1e-15
            else:
                max_cap = max(max_cap, abs(float(cap(x, h)) - alpha),
                              abs(reference - alpha))
    assert max_cap < 2e-13

    # In h=3, T is uniform. A uniform midpoint sum on this line has at
    # most four boundary bins for the union of two acceptance intervals.
    n = 200000
    t = (np.arange(n) + .5) * (2./n) - 1.
    max_line = 0.
    for u in (0., .2, .999, 1., 1.01, 1.2, 1.25, 1.7):
        for f, e, k in ((0., 1., 0.), (.6, .6, 0.), (1.1, .4, .6),
                        (.1, .02, .2)):
            norm = np.hypot(u+t, np.sqrt(1.-t*t))
            observed = (u+t) / norm * sqrt(e/max(e, k))
            direct = np.mean((observed >= .6) & (norm > f))
            predicted = conditional_power(e, 1., u/sqrt(e), 3, .2,
                                          floor=f, key_floor=k)
            max_line = max(max_line, abs(direct - float(predicted)))
    assert max_line <= 4./n
    assert abs(conditional_power(1., 1., 1., 3, .2) - .64) < 2e-15
    assert conditional_power(1., 1., 1.26, 3, .2) == 1.
    assert conditional_power(1., 1., 1.26, 3, .2, floor=.9) < 1.
    assert conditional_power(0., 1., 1., 3, .2) == 0.
    assert conditional_power(1., 0., 1.e-8, 3, .2) == 0.
    assert conditional_power(1., 0., np.nextafter(1.e-8, 1.), 3, .2) == 1.
    assert conditional_power(1.e-16, 0., 1., 3, .2, floor=0.) == 0.
    assert conditional_power(4.e-16, 0., 1., 3, .2, floor=0.) == 1.
    assert abs(conditional_power(.1, 1., 0., 3, .2, key_floor=0.) - .2) < 1e-15
    assert single_power(1.e-8, 0., 8, 40, 8, .01) == 0.

    # For r=2, m=4, q=1, both E and omega/pi are uniform. Directly
    # integrate 1-sin^2(z)/s^2 on its two possible intervals.
    alpha = .19
    theta = pi * alpha
    s = np.array([.12, .37, .72, .91, 1., 1.2, 3.6])
    high = np.arcsin(np.minimum(1., s))
    def integral(v):
        return v * (1. - .5/s**2) + np.sin(2.*v)/(4.*s**2)
    exact = alpha + (integral(high) + np.where(high > theta,
                       integral(high) - integral(theta), 0.))/pi
    case = single_power(1., s/np.sin(theta), 2, 4, 1, alpha,
                        floor=0., key_floor=0., report=True)
    max_circle = float(np.max(abs(case.power - exact)))
    assert max_circle < 1e-12 and case.analytic.all()
    assert abs(single_power(0., .5, 2, 4, 1, alpha, floor=.2) - .84) < 1e-14
    assert abs(single_power(0., .5, 2, 4, 1, alpha, floor=0.,
                            key_floor=.6) - (1.-.6*np.cos(theta)**2)) < 1e-14
    # With zero signal and uniform E, h=2 the key floor also yields a
    # closed-form correction. The large key floor forces the fallback.
    zero = single_power(1., 0., 2, 4, 1, alpha, key_floor=.7, report=True)
    expected = alpha - .7 * np.cos(theta)*np.sin(theta)/pi
    assert not zero.analytic and abs(zero.power-expected) < 1e-11
    # Deliberately unrelated deterministic norm ratios, no trained weights.
    settings = [(3, 8, 1, .5, .25, .1), (2, 6, 1, 1., 1.08, .11),
                (8, 40, 7, .13, .04, .01/4096), (8, 40, 4, .20, .041, .01/4096),
                (8, 40, 8, .082, .057, .01/4096)]
    ref_gap = 0.
    for r, m, q, b, mu, level in settings:
        a = single_power(b, mu, r, m, q, level, report=True)
        check, _ = reference_power(b, mu, r, m, q, level, atol=2e-12)
        ref_gap = max(ref_gap, abs(float(a.power)-check))
        assert a.analytic == ((r*q) % 2 == 0 and (r*(m-r-q)) % 2 == 0)
    assert ref_gap < 5.e-11
    block = single_power(np.array([.023, .12, .29])[:, None], .045,
                         8, 40, [0, 3, 8], .01/4096, report=True)
    assert block.power.shape == (3, 3) and block.analytic.all()
    assert np.all(block.quad_error + block.gate_bound < 1e-11)
    assert block.refine_gap.max() < 1.e-11
    assert np.allclose(block.power[:, 0], conditional_power(
        1., [.023, .12, .29], .045, 256, .01/4096), rtol=0., atol=1e-15)
    print(dict(cap_error=float(max_cap), line_error=float(max_line),
               circle_error=max_circle, reference_gap=ref_gap,
               refine_gap=float(block.refine_gap.max()),
               truncation=float(block.quad_error.max()),
               gate=float(block.gate_bound.max())))


if __name__ == "__main__":
    selftest()
