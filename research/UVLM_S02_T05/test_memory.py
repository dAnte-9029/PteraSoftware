"""Manufactured signals, independent of the private cases."""

from types import SimpleNamespace as S
import unittest
import numpy as np
from scipy.integrate import quad

from memory import Schedule, pulse
from march import clock


class ClockTest(unittest.TestCase):
    def test_integral(self):
        duration = 0.73
        for t in np.linspace(0, duration, 37):
            z, df, d2 = pulse(t, duration, 0.08)
            expected = quad(
                lambda s: 0.08 * np.sin(2 * np.pi * s / duration) ** 3, 0, t
            )[0]
            self.assertAlmostEqual(z, expected, places=13)
            if t and t < duration:
                h = 1e-6
                a, b = [pulse(t + x, duration, 0.08) for x in (-h, h)]
                np.testing.assert_allclose(
                    np.subtract(b[:2], a[:2]) / (2 * h), [df, d2], atol=1e-9
                )
        self.assertEqual(pulse(duration, duration, 0.08), (0, 0, 0))

    def test_boundary(self):
        c = S(dt=0.002, frequency=2.5)
        w = S(c=dict(offset=0.25, radius=0.012, root=0.069, pin=0.024))
        s = Schedule(600, 400, 5, 0.1)
        zero = Schedule(600, 400, 5, 0.0)
        for i in range(596, 1010):
            self.assertEqual(zero(i, c, w), clock(i, c, w))
            if i <= 605 or i >= 995:
                self.assertEqual(s.sample(i, c, w), zero.sample(i, c, w))
            a, b = [s.sample(i + x, c, w) for x in (-0.0005, 0.0005)]
            u = s.sample(i, c, w)
            for key, value in [
                ("q", 2 * np.pi * u["hz"]),
                ("beta", u["rate"]),
                ("rate", u["driveAcc"]),
            ]:
                self.assertAlmostEqual(
                    (b[key] - a[key]) / (0.001 * c.dt), value, places=6
                )
        self.assertGreater(s.sample(800, c, w)["warp"], 0)

    def test_invalid(self):
        for args in [(1, 0, 0.2), (2, 3, 1), (0, 0, -1)]:
            with self.assertRaises(ValueError):
                pulse(*args)
        with self.assertRaises(ValueError):
            Schedule(0, 8, 4, 0.1)


class Outputs(unittest.TestCase):
    def test_axes_and_action(self):
        from observe import translate
        import pandas as pd

        x = pd.DataFrame(
            dict(
                My=[0.0],
                Fz=[5.0],
                thrust=[2.0],
                root0_1=[3.0],
                root1_1=[0.0],
                root0_2=[1.0],
                root1_2=[2.0],
                root0_3=[0.0],
                root1_3=[0.0],
                slide=[0.01],
            )
        )
        y = translate(x, 0.08, 0.02, 0.16)
        self.assertAlmostEqual(y.MP[0], 0.44)
        self.assertAlmostEqual(y.RM[0], -0.68)
        self.assertEqual(y.RX[0], -6.0)
        self.assertEqual(y.RZ[0], 6.0)

    def test_no_rephasing(self):
        from contrast import compare, windows

        a = np.cos(np.arange(80) * np.pi / 40)
        b = np.roll(a, 2)
        r = compare(a, b, 0.01, 80, 0.01)
        self.assertAlmostEqual(r["phase"], -9.0)
        self.assertAlmostEqual(r["impulse"], 0.0)
        self.assertGreater(r["rms"], 0.1)
        w = dict(windows(80, 2, 2))
        self.assertEqual(w["1/4"], slice(160, 180))
        self.assertEqual(w["post2"], slice(240, 320))
        self.assertNotIn("phase", compare(a[:20], b[:20], 0.01, 80, 0.01))

    def test_interpolator(self):
        from memory import PathMotion
        from unittest.mock import patch
        from model import ry

        n = 12
        a = np.arange(n + 1)
        x = np.zeros((len(a), 3, 3))
        x[:, 1, 1] = a**2
        x[:, 2, 0] = a
        data = dict(x=x, r=np.array([[ry(0.02 * i)] * 3 for i in a]), angle=0.02 * a)
        b = S(start=0, w=S(roots=[0, 1]), c=S(dt=1.0), ref=lambda i: i)
        with patch("memory.stack", return_value=data):
            path = PathMotion(b, n)
        x, r, v = path.at(b, 3, dict(warp=0.5, beta=0.4))
        np.testing.assert_allclose(r[0], ry(0.4))
        np.testing.assert_allclose(r[1], ry(0.07))
        self.assertAlmostEqual(v, 0.07)
        self.assertAlmostEqual(x[1, 1], 12.25)
        for i in range(n + 1):
            p = path.at(b, i, dict(warp=0.0))
            np.testing.assert_array_equal(p[0], data["x"][i])


if __name__ == "__main__":
    unittest.main()
