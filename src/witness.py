"""Anchored top-k right-subspace score from Li et al., Witness Overlap (2026).

Adaptation of Eq. (2) only. The clean update anchors both differences.
No orientation decision, model prompts, gradients or dense updates are used.
"""
import numpy as np

TOP = 16
RTOL = 1e-10


def _pair(value, expected=None):
    b, a = value
    if np.iscomplexobj(b) or np.iscomplexobj(a):
        raise ValueError("expected real matrices")
    b, a = np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)
    if b.ndim != 2 or a.ndim != 2 or b.shape[1] != a.shape[0]:
        raise ValueError("incompatible low-rank pair")
    shape = b.shape[0], a.shape[1]
    if min(shape) == 0 or (expected is not None and shape != expected):
        raise ValueError("incompatible effective shape")
    if not np.isfinite(b).all() or not np.isfinite(a).all():
        raise ValueError("nonfinite factors")
    return b, a


def _operator_norm(b, a):
    if not b.shape[1]:
        return 0.
    rb = np.linalg.qr(b, mode="r")
    ra = np.linalg.qr(a.T, mode="r")
    return np.linalg.svd(rb @ ra.T, compute_uv=False)[0]


def _right(pair, clean, scale):
    """Leading right singular vectors (as rows) of BA - B0 A0."""
    b0, a0 = clean
    b, a = _pair(pair, (b0.shape[0], a0.shape[1]))
    if not b.shape[1] and not b0.shape[1]:
        return np.empty((0, a0.shape[1]))
    reference_scale = max(scale, _operator_norm(b, a))
    rb = np.linalg.qr(np.concatenate((b, b0), axis=1), mode="r")
    qa, ra = np.linalg.qr(np.concatenate((a.T, -a0.T), axis=1), mode="reduced")
    _, s, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
    rank = int(np.count_nonzero(s > RTOL * max(reference_scale, s[0])))
    return vt[:min(TOP, rank)] @ qa.T


class _Position:
    def __init__(self, refs, clean):
        self.clean = tuple(x.copy() for x in _pair(clean))
        self.scale = _operator_norm(*self.clean)
        by_rank = {}
        for idx, value in enumerate(refs):
            basis = _right(value, self.clean, self.scale)
            if len(basis):
                by_rank.setdefault(len(basis), []).append((idx, basis))
        self.groups = []
        for rows in by_rank.values():
            ids, bases = zip(*rows)
            self.groups.append((np.asarray(ids), np.stack(bases)))

    def compare(self, suspect, size):
        y = _right(suspect, self.clean, self.scale)
        out = np.zeros(size)
        if len(y):
            for ids, bases in self.groups:
                k = min(len(y), bases.shape[1])
                # Truncate BOTH sides to the same k, including when the
                # suspect's numerical rank differs from the registered rank.
                x = bases[:, :k, :].reshape(-1, bases.shape[-1])
                cross = (x @ y[:k].T).reshape(len(ids), k * k)
                out[ids] = np.einsum("ij,ij->i", cross, cross) / k
        return np.clip(out, 0., 1.)


class Registry:
    """Positionally aligned adapters. Equal-sized parameter blocks get equal weight."""
    def __init__(self, references, clean):
        refs = tuple(references)
        if not refs or not len(clean) or any(len(x) != len(clean) for x in refs):
            raise ValueError("nonempty, aligned references and anchor required")
        self.size = len(refs)
        self.positions = tuple(_Position((r[j] for r in refs), c)
                               for j, c in enumerate(clean))

    def score(self, suspect):
        """Return only the anchored overlap vector, larger indicating more overlap."""
        if len(suspect) != len(self.positions):
            raise ValueError("suspect module count differs from anchor")
        total = np.zeros(self.size)
        for pos, pair in zip(self.positions, suspect):
            total += pos.compare(pair, self.size)
        return {"witness_right": total / len(self.positions)}


def prepare(references, clean):
    return Registry(references, clean)


def _selftest():
    """Small deterministic algebra fixtures, never a research run."""
    import unittest

    def dense(x):
        return x[0] @ x[1]

    def pair(x):
        return x.copy(), np.eye(x.shape[1])

    def check(refs, clean, suspect):
        result = prepare(refs, clean).score(suspect)
        if list(result) != ["witness_right"]:
            raise AssertionError("unexpected metric")
        return result["witness_right"]

    class WitnessTests(unittest.TestCase):
        def test_unequal_rank_and_truncation(self):
            # The second (weaker) query direction must be dropped at rank one.
            c = np.diag([3., 1., 0.])
            x = np.diag([4., 1., 0.])
            z = np.diag([0., 1., 0.])
            refs = [[pair(c + m)] for m in [x, z, -z, np.zeros_like(z)]]
            result = check(refs, [pair(c)], [pair(c + x)])
            np.testing.assert_allclose(result, [1., 0., 0., 0.], atol=1e-13)
            self.assertAlmostEqual(check([[pair(c + x)]], [pair(c)], [pair(c + z)])[0], 0.)
            np.testing.assert_allclose(check(refs, [pair(c)], [pair(c)]), 0.)

        def test_cap_sixteen(self):
            x = np.diag(np.arange(20, 0, -1, dtype=float))
            y = x[:, np.roll(np.arange(20), 2)]
            c = np.zeros_like(x)
            score = check([[pair(x)]], [pair(c)], [pair(y)])
            self.assertAlmostEqual(score[0], 14 / 16, places=12)

        def test_signed_rotation_and_module_average(self):
            clean = [pair(np.zeros((4, 4)))] * 2
            x = np.array([[1.], [0.], [0.], [0.]])
            y = np.array([[.6], [.8], [0.], [0.]])
            refs = [[(x, x.T), (x, x.T)], [(x, -y.T), (x, -x.T)]]
            got = check(refs, clean, [(x, x.T), (x, -x.T)])
            np.testing.assert_allclose(got, [1., .68], atol=1e-13)

        def test_dense_equivalence_gauge_and_order(self):
            def low(rank, phase):
                ib = np.arange(7 * rank, dtype=float).reshape(7, rank)
                ia = np.arange(rank * 11, dtype=float).reshape(rank, 11)
                return np.cos((ib + phase) ** 2), np.sin((ia + phase) ** 2)
            anchor, query = low(2, .7), low(4, .15)
            refs = [low(2, .25), low(1, .37), low(3, .65), low(1, .88)]

            def basis(value):
                _, s, vt = np.linalg.svd(dense(value) - dense(anchor), full_matrices=False)
                return vt[:min(TOP, np.count_nonzero(s > s[0] * RTOL))]
            y = basis(query)
            expected = []
            for v in refs:
                x = basis(v)
                k = min(len(x), len(y))
                expected.append(np.sum((x[:k] @ y[:k].T) ** 2) / k)
            bank = prepare([[z] for z in refs], [anchor])
            np.testing.assert_allclose(bank.score([query])["witness_right"], expected, atol=1e-11)
            h = np.eye(4) + np.triu(np.ones((4, 4)), k=1) * .35
            rotated = (query[0] @ h, np.linalg.solve(h, query[1]))
            np.testing.assert_allclose(check([[z] for z in refs[::-1]], [anchor], [rotated]),
                                       expected[::-1], atol=1e-11)
            np.testing.assert_allclose(bank.score([anchor])["witness_right"], 0.)

        def test_delay_zero_and_validation(self):
            empty = (np.empty((3, 0)), np.empty((0, 4)))
            reg = prepare([[empty]], [empty])
            np.testing.assert_array_equal(reg.score([empty])["witness_right"], [0.])
            with self.assertRaises(ValueError):
                prepare([], [empty])
            with self.assertRaises(ValueError):
                reg.score([])
            with self.assertRaises(ValueError):
                reg.score([pair(np.eye(4))])
            with self.assertRaises(ValueError):
                reg.score([pair(np.full((3, 4), np.nan))])

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(WitnessTests))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    _selftest()
