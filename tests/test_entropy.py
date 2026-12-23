"""Analytical and generated checks. No cohort files or fitted study models are read."""
import itertools
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "charls_function_entropy" / "scripts"))
import national_core as primary
import numpy as np


def states(k):
    return np.asarray(list(itertools.product([0, 1], repeat=k)))


def independent_enumeration(model):
    """Use each unordered pair once and compute turnover from Hamming distances."""
    k = len(model["intercept"])
    bits = states(k)
    linear = np.asarray(model["intercept"]) + bits * model["autoregression"]
    log_weight = linear @ bits.T
    for i, j in itertools.combinations(range(k), 2):
        log_weight += model["edges"][i][j] * bits[:, i] * bits[:, j]
    raw = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    prob = raw / raw.sum(axis=1, keepdims=True)
    distance = (bits[:, None, :] != bits[None, :, :]).sum(axis=2)
    h = -(prob * np.log(prob)).sum(axis=1) / np.log(len(bits))
    return h, (distance * prob).sum(axis=1), -np.log(prob)


class EntropyChecks(unittest.TestCase):
    def test_uniform_profiles(self):
        for k in (4, 6, 9):
            with self.subTest(items=k):
                model = dict(intercept=np.zeros(k), autoregression=np.zeros(k),
                             edges=np.zeros((k, k)))
                h, e, loss = primary.lut(model)
                np.testing.assert_allclose(h, 1)
                np.testing.assert_allclose(e, k / 2)
                np.testing.assert_allclose(loss, k * np.log(2))
                np.testing.assert_array_equal(primary.net.state_code(states(k)),
                                              np.arange(2**k))

    def test_same_expected_turnover_different_entropy(self):
        # A two-item baseline with no difficulty. Both models expect one change.
        def summary(p):
            model = dict(intercept=np.log(p / (1 - p)), autoregression=np.zeros(2),
                         edges=np.zeros((2, 2)))
            h, e, _ = primary.lut(model)
            return h[0], e[0]

        h1, e1 = summary(np.full(2, 0.5))
        h2, e2 = summary(np.array([0.1, 0.9]))
        self.assertAlmostEqual(e1, e2)
        self.assertGreater(h1, h2)

    def test_fit_and_reconstruct(self):
        rng = np.random.default_rng(42)
        x = rng.integers(0, 2, size=(512, 4))
        y = np.where(rng.random(x.shape) < 0.6, x, rng.integers(0, 2, size=x.shape))
        model = primary.net.fit_network(x, y)
        edges = np.asarray(model["edges"])
        np.testing.assert_allclose(edges, edges.T)
        np.testing.assert_allclose(edges.diagonal(), 0)
        h, e, loss = primary.lut(model)
        for actual, expected in zip((h, e, loss), independent_enumeration(model)):
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        p = np.exp(-loss)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_allclose((loss * p).sum(axis=1) / np.log(p.shape[1]), h)


if __name__ == "__main__":
    unittest.main()

