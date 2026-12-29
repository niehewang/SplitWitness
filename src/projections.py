"""Numerical white-box comparisons for scaled LoRA updates (B, A).

The input order identifies corresponding matrices. All identities see the
same deterministic sign probes. No dense output-by-input update is built.

"""
from __future__ import annotations

import operator
import numpy as np

BITS = 128
PASS_BITS = 96
SIX = 6
REQUIRED = 5
RANK_RTOL = 1e-10


def _pair(pair, expected=None):
    b, a = pair
    if np.iscomplexobj(b) or np.iscomplexobj(a):
        raise ValueError("real factors required")
    b, a = np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)
    if b.ndim != 2 or a.ndim != 2 or b.shape[1] != a.shape[0]:
        raise ValueError("incompatible LoRA factors")
    shape = (b.shape[0], a.shape[1])
    if min(shape) == 0 or (expected is not None and shape != expected):
        raise ValueError("incompatible update dimensions")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite factors")
    return b, a


def _basis(b, a, scale=0.0):
    """Rows orthonormal in the input space of BA, and its spectral norm."""
    if b.shape[1] == 0:
        return np.empty((0, a.shape[1])), 0.0
    rb = np.linalg.qr(b, mode="r")
    qa, ra = np.linalg.qr(a.T, mode="reduced")
    _, s, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
    keep = s > RANK_RTOL * max(scale, s[0])
    return vt[keep] @ qa.T, s[0]


def _directions(seed, layer, shape):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, layer])))
    return tuple(2.0 * rng.integers(2, size=(BITS, dim), dtype=np.int8) - 1.0
                 for dim in shape)


def _responses(b, a, uv):
    u, v = uv
    return np.einsum("ir,ir->i", u @ b, v @ a.T)


class _Bank:
    """Compare a query with all references, including unequal effective ranks."""

    def __init__(self, features):
        values, bases = zip(*features)
        self.bits = np.stack(values) >= 0
        self.ranks = np.array([len(q) for q in bases])
        self.rows = np.concatenate(bases, axis=0)
        self.owners = np.repeat(np.arange(len(bases)), self.ranks)

    def match(self, values, basis):
        n = len(self.ranks)
        if len(basis) == 0:
            return np.full(n, BITS // 2, dtype=int), np.zeros(n), np.zeros(n)
        count = np.count_nonzero(self.bits == (values >= 0), axis=1)
        count[self.ranks == 0] = BITS // 2
        cross = self.rows @ basis.T
        trace = np.bincount(self.owners, weights=np.einsum("ij,ij->i", cross, cross),
                            minlength=n)
        dice = 2 * trace / (self.ranks + len(basis))
        overlap = trace / np.maximum(1, np.minimum(self.ranks, len(basis)))
        return count, np.clip(dice, 0, 1), np.clip(overlap, 0, 1)


class _Layer:
    def __init__(self, refs, clean, seed, index):
        b0, a0 = _pair(clean)
        self.clean = (b0.copy(), a0.copy())
        self.shape = (len(b0), a0.shape[1])
        self.uv = _directions(seed, index, self.shape)
        self.base_response = _responses(b0, a0, self.uv)
        self.base_scale = _basis(b0, a0)[1]
        raw, centered = zip(*(self.features(pair) for pair in refs))
        self.raw, self.centered = _Bank(raw), _Bank(centered)

    def features(self, pair):
        b, a = _pair(pair, self.shape)
        b0, a0 = self.clean
        z = _responses(b, a, self.uv)
        q, norm = _basis(b, a)
        # Concatenation factors BA - B0 A0 exactly, even at unequal ranks.
        dq, _ = _basis(np.concatenate((b, b0), axis=1),
                       np.concatenate((a, -a0), axis=0), max(norm, self.base_scale))
        return (z, q), (z - self.base_response, dq)

    def match(self, pair):
        raw, centered = self.features(pair)
        count, dice, hu = self.raw.match(*raw)
        c_count, c_dice, _ = self.centered.match(*centered)
        return count, c_count, dice, c_dice, hu


def _six_indices(n, policy_layers):
    if policy_layers is None:
        return np.linspace(0, n - 1, SIX, dtype=int) if n >= SIX else None
    idx = tuple(operator.index(i) for i in policy_layers)
    if len(idx) != SIX or len(set(idx)) != SIX or min(idx) < 0 or max(idx) >= n:
        raise ValueError("policy_layers must select six distinct in-range indices")
    return np.array(idx)


def _vote(counts):
    if counts.shape[-1] != SIX:
        raise ValueError("original vote requires six matrices")
    return (np.count_nonzero(counts >= PASS_BITS, axis=-1) >= REQUIRED).astype(float)


class Registry:
    """Cache common projections and registered subspaces for repeated queries."""

    def __init__(self, references, clean, seed, policy_layers=None):
        refs = tuple(references)
        if not refs or not len(clean) or any(len(r) != len(clean) for r in refs):
            raise ValueError("need nonempty, positionally aligned references and clean")
        self.six = _six_indices(len(clean), policy_layers)
        self.layers = tuple(_Layer((r[j] for r in refs), c, seed, j)
                            for j, c in enumerate(clean))

    def score_layers(self, suspect):
        """Return [reference, matrix] scores and integer sign-match counts."""
        if len(suspect) != len(self.layers):
            raise ValueError("suspect layer count differs from the registered count")
        rows = [layer.match(pair) for layer, pair in zip(self.layers, suspect)]
        names = ("yu_count", "yu_centered_count", "dice", "dice_centered", "hu_overlap")
        return {name: np.stack(values, axis=1) for name, values in zip(names, zip(*rows))}

    def score(self, suspect):
        """Return a vector of scores per method, one value per reference."""
        scores = self.score_layers(suspect)
        counts = scores.pop("yu_count")
        centered = scores.pop("yu_centered_count")
        result = {name: val.mean(axis=1) for name, val in scores.items()}
        result["yu128"] = counts.mean(axis=1) / BITS
        result["yu_centered"] = centered.mean(axis=1) / BITS
        result["yu_chance"] = 2.0 * result["yu128"] - 1.0
        if self.six is not None:
            six_counts = counts[:, self.six]
            result["yu_six"] = six_counts.mean(axis=1) / BITS
            result["yu_vote"] = _vote(six_counts)
        return result


def prepare(references, clean, seed: int, *, policy_layers=None) -> Registry:
    return Registry(references, clean, seed, policy_layers)


def batch(references, suspect, clean, seed: int, *, policy_layers=None) -> dict[str, np.ndarray]:
    return prepare(references, clean, seed, policy_layers=policy_layers).score(suspect)


def score(reference: list[tuple[np.ndarray, np.ndarray]],
          suspect: list[tuple[np.ndarray, np.ndarray]],
          clean: list[tuple[np.ndarray, np.ndarray]],
          seed: int, *, policy_layers=None) -> dict[str, float]:
    values = batch([reference], suspect, clean, seed, policy_layers=policy_layers)
    return {name: float(values[0]) for name, values in values.items()}
