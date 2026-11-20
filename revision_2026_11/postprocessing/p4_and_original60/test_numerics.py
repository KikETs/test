import unittest
import numpy as np
from numerics import fft_msd, fit, add_pop, add_pop_from_codes, mark_episodes, sigma_from_pop, first_peak_minimum


class NumericalChecks(unittest.TestCase):
    def test_fft_direct_multi_particle(self):
        x = np.random.default_rng(77).normal(size=(80, 7, 3)).cumsum(axis=0)
        y = fft_msd(x)
        direct = [0] + [np.mean(np.sum((x[k:] - x[:-k])**2, axis=2)) for k in range(1, len(x))]
        np.testing.assert_allclose(y, direct, rtol=1e-11, atol=1e-11)

    def test_population_original_and_optimized(self):
        rng = np.random.default_rng(78)
        for _ in range(20):
            codes = np.flatnonzero(rng.random(10000) < .01)
            a, b = np.zeros((101, 101)), np.zeros((101, 101))
            add_pop(a, codes)
            add_pop_from_codes(b, codes, 100, 100)
            np.testing.assert_array_equal(a, b)
            i, j = np.indices(a.shape)
            self.assertEqual((a * i).sum(), 100)
            self.assertEqual((a * j).sum(), 100)

    def test_contact_duration_and_censoring(self):
        c = np.zeros((2, 31), np.uint8)
        c[0, 1:7] = 1
        c[1, :22] = 1
        h, cens = mark_episodes(c)
        self.assertEqual(h[5], 1)
        self.assertEqual(h[21], 1)
        self.assertEqual(cens, 1)
        self.assertTrue(np.all(c[0, 1:7] == 1))
        self.assertTrue(np.all(c[1, :22] == 7))

    def test_conductivity_free_ions_units(self):
        p = np.zeros((101, 101)); p[1, 0] = 100; p[0, 1] = 100
        expected = 1.602176634e-19**2 / (1.380649e-23 * 353 * 100 * 1e-21) * 100 * (1e-7 + 2e-7)
        self.assertAlmostEqual(sigma_from_pop(p, 1e-7, 2e-7, 100, 353, 101) / expected, 1)

    def test_neutral_cluster_zero(self):
        p = np.zeros((101, 101)); p[1, 1] = 100
        self.assertEqual(sigma_from_pop(p, 1e-7, 2e-7, 100, 353, 101), 0)

    def test_signed_slope_preserved(self):
        t = np.linspace(0, 100, 1001)
        f = fit(t, 20 - .06 * t, 5, 20)
        self.assertAlmostEqual(f['D_cm2s'], -1e-7)
        self.assertEqual(f['status'], 'nonpositive_slope')

    def test_diffusion_units(self):
        t = np.linspace(0, 100, 1001)
        self.assertAlmostEqual(fit(t, .06 * t + .2, 5, 20)['D_cm2s'], 1e-7)

    def test_collective_common_translation(self):
        rng = np.random.default_rng(80)
        x = rng.normal(size=(200, 200, 3))
        shift = rng.normal(size=(200, 1, 3))
        q = x[:, :100].sum(axis=1) - x[:, 100:].sum(axis=1)
        moved = x + shift
        q2 = moved[:, :100].sum(axis=1) - moved[:, 100:].sum(axis=1)
        np.testing.assert_allclose(q, q2, atol=1e-12)

    def test_native_frame_unwrap(self):
        rng = np.random.default_rng(81)
        x = np.cumsum(rng.normal(scale=.02, size=(1000, 20, 3)), axis=0) + 3.9
        box = np.array([4., 4., 4.])
        wrapped = x % box
        delta = np.diff(wrapped, axis=0)
        delta -= box * np.rint(delta / box)
        unwrapped = np.concatenate([wrapped[:1], wrapped[:1] + np.cumsum(delta, axis=0)])
        np.testing.assert_allclose(unwrapped - unwrapped[0], x - x[0], atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
