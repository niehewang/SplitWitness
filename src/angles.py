"""Controlled principal-angle experiment. Importing this module never runs a grid."""
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.special import betainc, betaincinv

# The sibling detector and its dependencies use top-level imports.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from detector import scan
    from mark import key
finally:
    if __package__:
        del sys.path[0]


RANK = 8
M, D = 16, 40
MIX, EPSILON = .5, .10
MU, NU = MIX * EPSILON, 1. - MIX
GRID = (0, 3, 4, 6, 7, 8, 11, 16)
FULL = GRID.index(RANK)
ALPHA = .01 / 32 / 16
SEED = 2026122907
REPS = 128
ANGLE = np.linspace(0., 90., 31)
NOISE = np.r_[0., np.geomspace(1e-3, 1., 30)]
# Canonical coordinates. V, F and R are stored as rows.
U, H = np.split(np.eye(M), 2, axis=1)
V, F, R = np.split(np.eye(D)[:3 * RANK], 3, axis=0)
WEIGHTS = np.linspace(1.5, .5, RANK)
WEIGHTS /= np.linalg.norm(WEIGHTS)
SVD = (U, WEIGHTS, V)
ORIGINAL = (U * WEIGHTS) @ V
P = np.eye(D) - V.T @ V
Q = np.eye(M) - U @ U.T
FLOOR = 1e-8 * np.linalg.norm(WEIGHTS)
CUT = 1e-6 * np.linalg.norm(WEIGHTS)
BETA_A = RANK * (D - 2 * RANK) / 2.
BETA_B = RANK * RANK / 2.
# g^2 = 1-z_*^2, where Pr{cos >= z_*} = ALPHA/8 in dimension 2*BETA_A.
G_SQ = float(betaincinv(BETA_A - .5, .5, 2. * ALPHA / len(GRID)))
Z_STAR = float(np.sqrt(1. - G_SQ))


class Cell(NamedTuple):
    y0: np.ndarray
    interference: np.ndarray
    error: np.ndarray
    proj: np.ndarray
    active: np.ndarray
    delta: np.ndarray
    eta: np.ndarray
    leakage: np.ndarray
    noise_tail: np.ndarray
    valid: bool
    predicted: float
    energy_threshold: float
    identity_error: float


def _sincos(degrees):
    if not 0. <= degrees <= 90.:
        raise ValueError("angle outside [0,90]")
    if degrees == 0.:
        return 0., 1.
    if degrees == 90.:
        return 1., 0.
    x = np.deg2rad(degrees)
    return float(np.sin(x)), float(np.cos(x))


def _threshold(eta):
    """Required projected key energy, including the strict readout norm floor."""
    return float((max(eta / np.sqrt(G_SQ), eta + FLOOR) / MU) ** 2)


def _contour(degrees):
    """50% sufficient-condition boundary. Only defined for positive angles."""
    s, c = _sincos(degrees)
    if s == 0.:
        raise ValueError("no separation guarantee at zero angle")
    median_norm = float(np.sqrt(betaincinv(BETA_A, BETA_B, .5)))
    x = min(np.sqrt(G_SQ) * MU * median_norm, MU * median_norm - FLOOR) / NU
    return float(x * s / np.sqrt(1. - (x * c) ** 2))


def _design(degrees, tau):
    """Build the noise plane and check the closed forms without using any key."""
    s, c = _sincos(degrees)
    if not np.isfinite(tau) or not 0. <= tau <= 1.:
        raise ValueError("expected 0 <= tau <= 1")
    n = NU * ((c * U + s * H) * WEIGHTS) @ F
    e = (NU * tau) * ((s * U - c * H) * WEIGHTS) @ R
    y0 = MIX * ORIGINAL + n + e
    w = Q @ y0 @ P
    x = U.T @ y0 @ P
    ell = float(np.hypot(s, tau * c))
    basis = (s * F - tau * c * R) / ell if ell > 0. else F[:0]
    rank = int(np.count_nonzero(NU * ell * WEIGHTS > CUT))
    # The registered grid has either full rank or the exact collapsed origin.
    if ell > 0. and rank != RANK:
        raise ArithmeticError("the singular-value cutoff changes the designed rank")
    active = np.minimum(GRID, rank)
    valid = s > 0. and rank == RANK
    delta, eta, leakage, noise_tail = np.zeros((4, len(GRID)))
    err = 0.
    full_proj = None
    for i, q in enumerate(active):
        g = basis[:q]
        t = P - g.T @ g
        if i == FULL:
            full_proj = t
        leakage[i] = np.linalg.norm(w @ t)
        noise_tail[i] = np.linalg.norm(e @ P @ t)
        delta[i] = np.linalg.norm(x @ t)
        # Use the tail weight directly to avoid cancellation at full rank.
        retained = float(WEIGHTS[:q] @ WEIGHTS[:q])
        omitted = float(WEIGHTS[q:] @ WEIGHTS[q:])
        expected = NU * np.sqrt(retained * ((tau / ell) ** 2 if ell else 0.)
                                + omitted * (c * c + (tau * s) ** 2))
        err = max(err, abs(delta[i] - expected))
        if valid:
            a = (c / s) * H.T
            rhs = a @ w @ t + (U.T - a @ Q) @ e @ P @ t
            err = max(err, float(np.linalg.norm(x @ t - rhs)))
            eta[i] = (c * leakage[i] + noise_tail[i]) / s
            err = max(err, delta[i] - eta[i])
    predicted, threshold = 0., 0.
    if valid:
        # Full projection has zero leakage in exact arithmetic. Avoid dividing
        # its numerical roundoff by a small sine when evaluating the theory.
        exact_eta = NU * tau / ell
        err = max(err, abs(eta[FULL] - exact_eta), abs(delta[FULL] - exact_eta))
        threshold = _threshold(exact_eta)
        predicted = float(betainc(BETA_B, BETA_A, max(0., 1. - threshold)))
    if err > 2e-11 or not np.isfinite(err):
        raise ArithmeticError("matrix projection disagrees with geometric identity")
    return Cell(y0, n, e, full_proj, active, delta, eta, leakage, noise_tail,
                valid, predicted, threshold, float(err))


def _trials(cell, keys):
    """Call the production detector once per marked matrix. First axis = trial."""
    size = len(keys)
    local_p = np.empty((size, len(GRID)))
    scores = np.empty_like(local_p)
    adjusted = np.empty(size)
    for i, k in enumerate(keys):
        observed = cell.y0 + MU * (U @ k)
        p, _, pp, zz = scan(SVD, observed, k[None, :, :], grid=GRID, dense=True)
        adjusted[i] = p[0]
        local_p[i], scores[i] = pp[:, 0], zz[:, 0]
    if not (np.isfinite(scores).all() and ((0. <= local_p) & (local_p <= 1.)).all()):
        raise ArithmeticError("invalid scan output")
    if not np.array_equal(adjusted, np.minimum(1., len(GRID) * local_p.min(axis=1))):
        raise ArithmeticError("unexpected multiplicity correction")
    projected = keys @ cell.proj
    energy = np.sum(projected ** 2, axis=(1, 2))
    noise = U.T @ cell.y0 @ cell.proj
    expected = MU * projected + noise
    mag = np.linalg.norm(expected, axis=(1, 2))
    if np.any(energy < 1e-14):
        raise ArithmeticError("key projection numerically zero")
    true_cos = np.sum(projected * expected, axis=(1, 2)) / (
        np.sqrt(energy) * np.maximum(mag, FLOOR))
    true_cos[mag <= FLOOR] = 0.
    h = RANK * (D - RANK - cell.active[FULL])
    measured_cos = scores[:, FULL] / np.sqrt(h)
    gap = np.max(np.abs(measured_cos - true_cos))
    if not gap < 1e-9:
        raise ArithmeticError("detector disagrees with independent projection")
    certified = (energy > cell.energy_threshold) & cell.valid
    reject = adjusted <= ALPHA
    reject0 = local_p[:, 0] <= ALPHA
    reject8 = local_p[:, FULL] <= ALPHA / len(GRID)
    if np.any(certified & ~reject8) or np.any(reject8 & ~reject):
        raise ArithmeticError("sufficient condition or scan implication violated")
    return dict(local_p=local_p, scores=scores, adjusted_p=adjusted,
                projected_energy=energy, cosine8=measured_cos,
                reject_scan=reject, reject_q0=reject0, reject_q8=reject8,
                guaranteed=certified, cosine_error=float(gap))


def _cancellation(k):
    """A separate target-dependent interfering matrix, excluded from the grid."""
    marked_part = MU * (U @ k)
    n = -marked_part
    observed = MIX * ORIGINAL + (marked_part + n)
    adjusted, _, local, _ = scan(SVD, observed, k[None], grid=GRID, dense=True)
    if adjusted[0] != 1. or not np.all(local == 1.) or np.linalg.norm(Q @ n) != 0.:
        raise ArithmeticError("exact cancellation should give no evidence")
    return dict(cancel_observed=observed, cancel_interference=n,
                cancel_local_p=local[:, 0], cancel_adjusted_p=adjusted[0])


def _config():
    return dict(rank=RANK, output_dim=M, input_dim=D, model_fraction=MIX,
                mark_strength=EPSILON, signal_norm=MU, nuisance_norm=NU,
                root_seed=SEED, repetitions=REPS, scan_grid=list(GRID),
                theta_deg=ANGLE.tolist(), tau=NOISE.tolist(),
                axes=["tau", "theta_deg", "trial", "scan_cap"],
                alpha_module=ALPHA, alpha_scan_component=ALPHA / len(GRID),
                floor=float(FLOOR), svd_cutoff=float(CUT), critical_cosine=Z_STAR,
                beta_shape=[BETA_A, BETA_B], dtype="float64",
                common_keys=True, dense=True, numpy=np.__version__)


def _summarize(out):
    valid = out["bound_valid"]
    if not np.any(valid):
        raise ValueError("at least one positive angle is required")
    outcome = out["reject_scan"].astype(np.int8) - out["reject_q0"].astype(np.int8)
    for field, src in [("rate_scan", "reject_scan"), ("rate_q0", "reject_q0"),
                       ("rate_q8", "reject_q8"), ("rate_guaranteed", "guaranteed")]:
        out[field] = out[src].mean(axis=-1)
    out["rate_difference"] = outcome.mean(axis=-1)
    out["paired_se"] = outcome.std(axis=-1, ddof=1) / np.sqrt(outcome.shape[-1])
    return dict(grid_cells=int(outcome.shape[0] * outcome.shape[1]),
                marked_observations=int(outcome.size),
                eligible_cells=int(valid.sum()),
                scan_wins=int((outcome > 0).sum()), scan_losses=int((outcome < 0).sum()),
                ties=int((outcome == 0).sum()),
                max_identity_error=float(out["identity_error"].max()),
                max_cosine_error=float(out["cosine_error"].max()),
                max_full_bound_gap=float(np.abs(
                    out["eta"][..., FULL][valid] - out["delta"][..., FULL][valid]).max()),
                violations=int((out["guaranteed"] & ~out["reject_scan"]).sum()),
                cancellation_p=float(out["cancel_adjusted_p"]))


def run(path):
    """Write the prespecified NPZ to a new file and return a JSON-safe report."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.stack([key(V, s) for s in np.random.SeedSequence(SEED).spawn(REPS)])
    out = dict(theta_deg=ANGLE, tau=NOISE, scan_cap=np.asarray(GRID),
               keys=keys, weights=WEIGHTS, alpha_module=np.array(ALPHA),
               contour_tau50=np.array([_contour(float(a)) if a > 0. else 0.
                                       for a in ANGLE]))
    out.update(_cancellation(keys[0]))
    shape = (len(NOISE), len(ANGLE))
    for i, tau in enumerate(NOISE):
        for j, deg in enumerate(ANGLE):
            cell = _design(float(deg), float(tau))
            data = _trials(cell, keys)
            data.update(q_effective=cell.active, delta=cell.delta, eta=cell.eta,
                        leakage=cell.leakage, noise_tail=cell.noise_tail,
                        bound_valid=cell.valid, power_floor=cell.predicted,
                        energy_threshold=cell.energy_threshold, identity_error=cell.identity_error)
            for name, value in data.items():
                x = np.asarray(value)
                if i == 0 and j == 0:
                    out[name] = np.empty(shape + x.shape, dtype=x.dtype)
                out[name][i, j] = x
    report = {"config": _config(), "summary": _summarize(out)}
    out["report_json"] = np.array(json.dumps(report, ensure_ascii=False, allow_nan=False))
    with path.open("xb") as f:
        np.savez_compressed(f, **out)
    return report
