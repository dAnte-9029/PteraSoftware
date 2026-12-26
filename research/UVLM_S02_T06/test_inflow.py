"""Independent synthetic checks. No aircraft files."""

from types import SimpleNamespace
import unittest
import numpy as np
from inflow import bands, harmonic, metrics, periodic, proxy, observables, window


class ProbeTest(unittest.TestCase):
    def test_age_and_causality(self):
        c = SimpleNamespace(ns=1, dt=0.1, chord=1.0, flow=np.array([1.0, 0.0, 0.0]))
        e = np.arange(72.0).reshape(6, 2, 2, 3)
        r = np.arange(10.0).reshape(5, 2, 1)
        a, b = list(bands(e, r, 3, c, [1]))
        np.testing.assert_allclose(a[-1], 0.1)
        np.testing.assert_allclose(b[-1], [0.2, 0.3, 0.2, 0.3])
        np.testing.assert_array_equal(b[1], [2, 0, 3, 1])
        np.testing.assert_allclose(b[0][0][1], e[1, 0, 1] + 0.3 * c.flow)
        e[4:] = np.nan
        r[3:] = np.nan
        for old, new in zip([a, b], bands(e, r, 3, c, [1])):
            for x, y in zip(old, new):
                np.testing.assert_array_equal(x, y)

    def test_uniform_and_reflection(self):
        v = np.array([[[2.0, 1.0, 2.0], [2.0, -1.0, 2.0]]])
        o = observables(v, False, 2.0)
        np.testing.assert_allclose(o[..., 4:], [[[45, 9], [45, 9]]])
        a = observables(v, True, 2.0)[0, :, 4]
        self.assertAlmostEqual(a[0], -a[1])
        p = np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]])
        val = proxy(v, p, np.ones(2), False, 2.0, np.pi)
        np.testing.assert_allclose(val, [[16, 4 * np.pi, 0, -4 * np.pi, 0]])
        v[..., 1:] = 0
        np.testing.assert_equal(proxy(v, p, np.ones(2), True, 2.0, 1.0)[0, 1:], 0.0)

    def test_weights_and_clock(self):
        x = np.array([[[1.0], [3.0]]])
        m = metrics(x, np.array([1.0, 3.0]))
        self.assertAlmostEqual(m["mean"][0], 2.5)
        self.assertAlmostEqual(m["rms"][0], np.sqrt(7))
        np.testing.assert_array_equal(
            window(np.arange(4), 1, 3), [False, False, True, True]
        )
        t = np.arange(8) / 8
        table = np.cos(2 * np.pi * t + 0.2)
        np.testing.assert_allclose(periodic(table, t - 1), table)
        np.testing.assert_allclose(harmonic(table, t, 1), np.exp(0.2j))


if __name__ == "__main__":
    unittest.main()
