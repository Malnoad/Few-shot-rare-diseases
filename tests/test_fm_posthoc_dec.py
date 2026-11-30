"""P11 and P12 (fm_posthoc_dec.py) on small synthetic inputs: the per-draw unit, the fixed words, the ridge,
the projection and the variance-matched control."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fm_posthoc_dec as dec  # noqa: E402


class PerDraw(unittest.TestCase):
    def test_folds_pooled_per_draw_then_mean_over_k(self):
        totals = np.array([2, 4])
        hits = {(0, 1, 0): [1, 2], (1, 1, 0): [1, 0], (0, 1, 1): [0, 1], (1, 1, 1): [1, 1],
                (0, 2, 0): [1, 2], (1, 2, 0): [1, 2], (0, 2, 1): [0, 0], (1, 2, 1): [0, 0]}
        out = dec.per_draw_macro({k: np.array(v) for k, v in hits.items()}, totals, ks=(1, 2))
        np.testing.assert_allclose(out[1], [0.75, 0.5])
        np.testing.assert_allclose(out[2], [1.0, 0.0])
        np.testing.assert_allclose(out["mean"], [0.875, 0.25])  # the mean of these is fm_demo's 0.5625

    def test_summary_and_words(self):
        s = dec.paired_summary(np.array([0.1, 0.2, -0.05, 0.0]))
        self.assertEqual((s["above"], s["at"], s["below"]), (2, 1, 1))
        self.assertEqual(dec.p11_word(dict(p05=0.01, p95=0.3)), "size-only ahead")
        self.assertEqual(dec.p11_word(dict(p05=-0.3, p95=-0.01)), "MIRAGE ahead")
        self.assertEqual(dec.p11_word(dict(p05=-0.1, p95=0.2)), "not separated")
        band = list(np.linspace(-0.01, 0.01, 20))
        self.assertEqual(dec.band_word(-0.05, band), "drop beyond the random band")
        self.assertEqual(dec.band_word(0.05, band), "rise beyond the random band")
        self.assertEqual(dec.band_word(0.0, band), "within the random band")


class Removal(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.standard_normal((120, 30))
        self.cue = self.x @ rng.standard_normal(30) + 0.1 * rng.standard_normal(120)

    def test_ridge_finds_a_linear_cue_and_removal_destroys_it(self):
        self.assertGreater(dec.inner_r2(self.x, self.cue).max(), 0.9)
        w, _ = dec.Ridge(self.x).coef(self.cue, 0.1)
        basis = dec.orthonormal(w[:, None])
        self.assertLess(dec.inner_r2(dec.project_out(self.x, basis), self.cue).max(), 0.2)

    def test_basis_stays_orthonormal_when_extended(self):
        rng = np.random.default_rng(1)
        basis = dec.extend_basis(np.zeros((30, 0)), rng.standard_normal((30, 4)))
        basis = dec.extend_basis(basis, np.column_stack([basis[:, 0], rng.standard_normal(30)]))  # one repeat
        self.assertEqual(basis.shape[1], 5)
        np.testing.assert_allclose(basis.T @ basis, np.eye(5), atol=1e-10)

    def test_span_control_lies_in_the_span_of_the_rows(self):
        rng = np.random.default_rng(2)
        rows = rng.standard_normal((8, 30))  # a span of 8 directions in 30 dimensions
        centred = rows - rows.mean(axis=0)
        ctrl = dec.span_control(centred, 4, rng)
        self.assertEqual(ctrl.shape, (30, 4))
        residual = ctrl - dec.orthonormal(centred.T) @ (dec.orthonormal(centred.T).T @ ctrl)
        self.assertLess(np.abs(residual).max(), 1e-10)
        self.assertGreater(dec.variance_share(centred, ctrl), 4 / 30)  # more than a random direction would remove


if __name__ == "__main__":
    unittest.main()
