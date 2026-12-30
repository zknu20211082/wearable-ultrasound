"""Small deterministic checks with simulated data only."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from refinement import PHASE, adaptive, partition, summarize, warp


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.x = rng.normal(size=(10, 96, 4))
        self.y = self.x[:, :, :2] + rng.normal(0, 0.01, (10, 96, 2))

    def test_common_test_set(self):
        for k in range(1, 6):
            tr, te = partition(np.arange(10), k)
            self.assertEqual(list(te), list(range(5, 10)))
            self.assertLess(tr.max(), te.min())

    def test_ineligible(self):
        with self.assertRaises(ValueError):
            partition(np.arange(6), 3)

    def test_test_labels_never_used(self):
        y = self.y.copy()
        y[3:] += 99
        p, a = adaptive(self.x, self.y, 3)
        q, b = adaptive(self.x, y, 3)
        np.testing.assert_allclose(p, q)
        self.assertEqual(a, b)

    def test_constant_predictors(self):
        p, _ = adaptive(self.x * 0, self.y, 5)
        np.testing.assert_allclose(p, np.broadcast_to(self.y[:5].mean(0), p.shape))

    def test_recover_linear_signal(self):
        p, _ = adaptive(self.x, self.y, 5)
        self.assertLess(np.mean((p - self.y[5:]) ** 2), 0.001)

    def test_warp(self):
        trajectory = np.stack([PHASE, PHASE**2], axis=1)
        for shift in (-0.2, 0, 0.2):
            w = warp(trajectory, shift)
            np.testing.assert_allclose(w[[0, -1]], trajectory[[0, -1]])
            self.assertTrue((np.diff(w[:, 0]) > 0).all())

    def test_error_identity(self):
        y = self.y[5:]
        mu = y.mean(0)
        b = self.y[:3].mean(0)
        self.assertAlmostEqual(
            np.mean((y - b) ** 2), np.mean((y - mu) ** 2) + np.mean((b - mu) ** 2)
        )

    def test_participant_weighting(self):
        f = pd.DataFrame({"gain": [0.1, 0.2, 0.3]})
        v = summarize(f, ["gain"]).iloc[0]
        self.assertAlmostEqual(v["mean"], 0.2)
        self.assertEqual(v.n, 3)
