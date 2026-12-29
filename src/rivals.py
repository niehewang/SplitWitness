"""Weight-only scores for a registry of scaled (B, A) factors.

Kawamoto et al. (20)–(22), aligned-coordinate AWM, Trace and spectral alignment
of Chen et al., plus stronger controls that also receive the clean adapter.
No data, embeddings, dense layer updates, or stochastic probes are needed.
"""
from __future__ import annotations

import operator
import numpy as np


def _pair(pair, shape=None):
    b, a = pair
    if np.iscomplexobj(b) or np.iscomplexobj(a):
        raise ValueError("real factors required")
    b, a = np.asarray(b, dtype=float), np.asarray(a, dtype=float)
    if b.ndim != 2 or a.ndim != 2 or b.shape[1] != a.shape[0]:
        raise ValueError("incompatible factors")
    dims = (b.shape[0], a.shape[1])
    if not min(dims) or (shape is not None and dims != shape):
        raise ValueError("incompatible module shapes")
    if not np.isfinite(b).all() or not np.isfinite(a).all():
        raise ValueError("nonfinite factors")
    return b, a


def _div(x, y):
    return np.divide(x, y, out=np.zeros(np.broadcast(x, y).shape), where=np.asarray(y) > 0.)


def _cos(x, d, e):
    return np.clip(_div(x, np.sqrt(d) * np.sqrt(e)), -1., 1.)


def _positive_diff(d, e):
    """Recognize roundoff-scale cancellation in differences of squared norms."""
    return np.where(d - e > 128 * np.finfo(float).eps * np.maximum(d, np.abs(e)), d - e, 0.)


def _sum_sq(x):
    return np.einsum("...ij,...ij->...", x, x)


class _Kernel:
    """U-centered linear kernel contractions, without an input-width Gram."""

    def __init__(self, b, a):
        m = a.shape[-1]
        # For X=(BA)^T the kernel XX^T is T^T T with T=R_B A.
        self.t = np.linalg.qr(b, mode="r") @ a
        self.diag = np.einsum("...ij,...ij->...j", self.t, self.t)
        self.row = np.einsum("...ij,...i->...j", self.t, self.t.sum(axis=-1)) - self.diag
        self.total = self.row.sum(axis=-1)
        tr2 = _sum_sq(self.t @ self.t.swapaxes(-1, -2))
        if m <= 3:
            self.norm = np.zeros(len(b))
            return
        hs = (tr2 - np.einsum("ij,ij->i", self.diag, self.diag)
              + self.total**2 / ((m - 1) * (m - 2))
              - 2. * np.einsum("ij,ij->i", self.row, self.row) / (m - 2))
        self.norm = np.sqrt(np.where(hs > 1e-12 * tr2, hs, 0.))

    def score(self, other):
        m = self.t.shape[-1]
        if m <= 3:
            return np.zeros(len(self.t))
        # Factor 1/[m(m-3)] cancels in normalized unbiased HSIC.
        hs = (_sum_sq(self.t @ other.t[0].T) - self.diag @ other.diag[0]
              + self.total * other.total[0] / ((m - 1) * (m - 2))
              - 2. * (self.row @ other.row[0]) / (m - 2))
        return np.clip(np.abs(_div(hs, self.norm * other.norm[0])), 0., 1.)


def _left(b, a):
    """Left singular frames of batched BA, with no null-space completion."""
    if b.shape[-1] == 0:
        return b, np.zeros(len(b), dtype=int)
    q, rb = np.linalg.qr(b, mode="reduced")
    ra = np.linalg.qr(a.swapaxes(-1, -2), mode="r")
    u, s, _ = np.linalg.svd(rb @ ra.swapaxes(-1, -2), full_matrices=False)
    # A relative threshold alone would retain roundoff when BA cancels.
    floor = 64. * np.finfo(float).eps * np.sqrt(_sum_sq(b) * _sum_sq(a))
    keep = s[:, :256] > np.maximum(1e-10 * s[:, :1], floor[:, None])
    ranks = keep.sum(axis=1)
    k = int(ranks.max())
    return q @ (u[:, :, :k] * keep[:, None, :k]), ranks


class _Left:
    """Chen et al. §5. Shared full subspaces must give exact ties."""

    def __init__(self, b, a):
        self.frames, self.ranks = _left(b, a)
        self.shared = False
        if self.ranks[0] > 0 and np.all(self.ranks == self.ranks[0]):
            u = self.frames[0]
            error = self.frames - u @ (u.T @ self.frames)
            self.shared = np.max(_sum_sq(error)) <= 1e-24 * self.ranks[0]

    def score(self, b, a):
        frame, rank = _left(b[None], a[None])
        out = np.zeros(len(self.ranks))
        if not rank[0]:
            return out
        # A compressed query may force truncation of the reference, where
        # equality of full column spaces does not imply equality of top-k.
        common = self.shared and rank[0] >= self.ranks[0]
        sizes = np.minimum(self.ranks[:1] if common else self.ranks, rank[0])
        for k in np.unique(sizes):
            if not k:
                continue
            idx = np.flatnonzero(sizes == k)
            cross = self.frames[idx, :, :k].swapaxes(1, 2) @ frame[0, :, :k]
            sv = np.linalg.svd(cross, compute_uv=False)
            out[idx] = sv[:, -min(3, k):].mean(axis=1).clip(0., 1.)
        if common:
            out.fill(out[0])
        return out


class _Module:
    """Packed rank coordinates of M references followed by the clean module."""

    def __init__(self, refs, clean):
        b0, a0 = _pair(clean)
        self.shape = (len(b0), a0.shape[1])
        pairs = [_pair(ref, self.shape) for ref in refs] + [(b0, a0)]
        self.n = n = len(pairs)
        self.r = r = max(1, max(len(a) for _, a in pairs))
        b = np.zeros((n, self.shape[0], r))
        a = np.zeros((n, r, self.shape[1]))
        for j, (bj, aj) in enumerate(pairs):
            b[j, :, :len(aj)] = bj
            a[j, :len(aj)] = aj
        self.kernel = _Kernel(b[:-1], a[:-1])
        self.left = _Left(b[:-1], a[:-1])
        self.bt = np.ascontiguousarray(b.transpose(0, 2, 1)).reshape(n*r, -1)
        self.a = a.reshape(n*r, -1)

    def gram(self):
        n, r = self.n, self.r
        g = np.empty((n, n))
        # Chunk the r-by-r contractions across users. Only the resulting M-by-M
        # registry matrix is passed on to the least-squares solver.
        step = max(1, (1 << 20) // (n*r*r))
        for first in range(0, n, step):
            end = min(first + step, n)
            sl = slice(first*r, end*r)
            block = self.bt[sl] @ self.bt.T
            block *= self.a[sl] @ self.a.T
            g[first:end] = block.reshape(end-first, r, n, r).sum(axis=(1, 3))
        return (g + g.T) * .5

    def match(self, pair):
        b, a = _pair(pair, self.shape)
        col = np.einsum("ij,ij->i", self.bt @ b, self.a @ a.T)
        dots = col.reshape(self.n, self.r).sum(axis=1)
        energy = max(0., np.einsum("ij,ij->", b.T @ b, a @ a.T))
        alignment = self.kernel.score(_Kernel(b[None], a[None]))
        return dots, energy, alignment, self.left.score(b, a)


class _Dictionary:
    """Columns are whole-adapter unit vectors, never assembled explicitly."""

    def __init__(self, gram):
        self.scale = np.sqrt(np.maximum(0., np.diag(gram)))
        c = _div(gram, np.outer(self.scale, self.scale))
        vals, vecs = np.linalg.eigh((c + c.T) * .5)
        keep = vals > 1e-12 * max(vals[-1], 0.)
        self.rank = int(keep.sum())
        self.inverse = (vecs[:, keep] / vals[keep]) @ vecs[:, keep].T

    def evaluate(self, dots):
        mf = _div(dots, self.scale)
        return mf, self.inverse @ mf


def _trace_features(energy, width):
    # Last axis is block-major, e.g. Q,K,V,O,Q,K,V,O,...
    x = np.sqrt(energy).reshape(energy.shape[:-1] + (-1, width))
    centered = x - x.mean(axis=-2, keepdims=True)
    norm = np.linalg.norm(centered, axis=-2, keepdims=True)
    stable = norm > 1e-12 * np.linalg.norm(x, axis=-2, keepdims=True)
    return _div(centered, np.where(stable, norm, 0.))


class Registry:
    """Precompute common geometry and the two joint least-squares maps."""

    def __init__(self, references, clean, *, awm_indices=None, block_size=None):
        refs = tuple(references)
        n = len(clean)
        if not refs or not n or any(len(ref) != n for ref in refs):
            raise ValueError("nonempty equal-length adapters required")
        width = (4 if n % 4 == 0 else 1) if block_size is None else operator.index(block_size)
        if width < 1 or n % width:
            raise ValueError("block_size must be a positive divisor of the module count")
        self.width = width
        if awm_indices is None:
            awm_indices = [i for i in range(n) if i % width < 2]
        ids = [operator.index(i) for i in awm_indices]
        if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= n:
            raise ValueError("awm_indices must be distinct valid module positions")
        self.awm_indices = np.asarray(ids)
        self.modules = []
        total = np.zeros((len(refs), len(refs)))
        offsets = np.zeros_like(total)
        energy, cr, base, delta = [], [], [], []
        for j, c in enumerate(clean):
            layer = _Module((r[j] for r in refs), c)
            self.modules.append(layer)
            g = layer.gram()
            inner = g[:-1, -1]
            ref_norm = np.maximum(np.diag(g)[:-1], 0.)
            cn = max(0., g[-1, -1])
            diff_norm = _positive_diff(ref_norm + cn, 2. * inner)
            h = g[:-1, :-1] - inner[:, None] - inner[None, :] + cn
            invalid = diff_norm == 0.
            h[invalid, :] = h[:, invalid] = 0.
            np.fill_diagonal(h, diff_norm)
            total += g[:-1, :-1]
            offsets += h
            energy.append(ref_norm)
            cr.append(inner.copy())
            base.append(cn)
            delta.append(diff_norm)
        self.rr = np.stack(energy, axis=1)
        self.rc = np.stack(cr, axis=1)
        self.cc = np.array(base)
        self.ee = np.stack(delta, axis=1)
        profile = self.rr
        if np.all(np.abs(profile - profile[:1]) <= 1e-12 * np.maximum(profile, profile[:1])):
            profile = np.broadcast_to(profile.mean(axis=0, keepdims=True), profile.shape)
        self.trace = _trace_features(profile, self.width)
        self.raw = _Dictionary(total)
        self.center = _Dictionary(offsets)

    def score(self, suspect):
        if len(suspect) != len(self.modules):
            raise ValueError("suspect length mismatch")
        rows = [mod.match(x) for mod, x in zip(self.modules, suspect)]
        dots, energy, align, directions = (np.stack(x, axis=-1) for x in zip(*rows))
        rs, cs = dots[:-1], dots[-1]
        cc, rc, ee = self.cc, self.rc, self.ee
        mf, ls = self.raw.evaluate(rs.sum(axis=1))
        # E = R-C. Use the observed difference S-C or remove the least-squares
        # fitted clean component of S, globally or separately at every module.
        es = rs - cs
        ec = rc - cc
        vv = _positive_diff(energy + cc, 2. * cs)
        ev = np.where((ee > 0) & (vv > 0), es - ec, 0.)
        dot = ev.sum(axis=1)
        _, cls = self.center.evaluate(dot)
        local_coef = _div(cs, cc)
        local_energy = _positive_diff(energy, local_coef * cs)
        global_coef = _div(cs.sum(), cc.sum())
        global_energy = _positive_diff(energy.sum(), global_coef * cs.sum())
        fitted = (es - ec * global_coef).sum(axis=1)
        trend = _trace_features(energy, self.width)
        by_depth = directions.reshape(len(directions), -1, self.width)
        return {
            "kaw_cos": np.abs(_div(mf, np.sqrt(energy.sum()))).clip(0., 1.),
            "kaw_mf": np.abs(mf),
            "kaw_ls": np.abs(ls),
            "center_dot": dot,
            "center_cos": _cos(dot, ee.sum(axis=1), vv.sum()),
            "center_local": _cos(ev, ee, vv).mean(axis=1),
            "center_ls": np.abs(cls),
            "fit_cos": _cos(fitted, ee.sum(axis=1), global_energy),
            "fit_local": _cos(es - ec * local_coef, ee, local_energy).mean(axis=1),
            "awm": align[:, self.awm_indices].mean(axis=1),
            "awm_all": align.mean(axis=1),
            "trace": np.einsum("mlc,lc->mc", self.trace, trend).mean(axis=1).clip(-1., 1.),
            "chen": np.sort(by_depth, axis=1)[:, :3].mean(axis=(1, 2)),
        }


def prepare(references, clean, seed=0, *, awm_indices=None, block_size=None):
    """The seed is accepted for compatibility. Registration is deterministic."""
    return Registry(references, clean, awm_indices=awm_indices, block_size=block_size)


def batch(references, suspect, clean, seed=0, **kwargs):
    return prepare(references, clean, seed, **kwargs).score(suspect)


def score(reference, suspect, clean, seed=0, **kwargs):
    """A one-entry dictionary for single-reference calls. Use batch for joint LS."""
    return {k: float(v[0]) for k, v in batch([reference], suspect, clean, seed, **kwargs).items()}
