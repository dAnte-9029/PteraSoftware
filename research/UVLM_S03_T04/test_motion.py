"""Synthetic checks for the hinge interface."""

import unittest

import numpy as np

from motion import hinged, ramp_state


class MotionTest(unittest.TestCase):
    def test_boundaries(self):
        for t in [-1, 0, 2, 3]:
            self.assertEqual(ramp_state(t, 2, -3), (-3 if t >= 2 else 0, 0, 0))
        self.assertEqual(ramp_state(1, 2, 4), (2, 3.75, 0))
        with self.assertRaises(ValueError):
            ramp_state(1, 0, 1)

    def test_rates(self):
        eps = 1e-6
        for t in [0.4, 1.2, 1.7]:
            def sample(time):
                return np.array(ramp_state(time, 2, -0.4))

            diff = (sample(t + eps) - sample(t - eps)) / (2 * eps)
            np.testing.assert_allclose(diff[:2], sample(t)[1:], atol=1e-8)

    def test_joint(self):
        base = np.array([2., 3., 4.])
        chord = np.array([1., 0., 0.])
        axis = [0., 0., 2.]
        point = base + 3 * chord
        p, c, v = hinged(point, chord, base, axis, np.pi / 2, -2.)
        np.testing.assert_allclose(p, base + [0., 3., 0.])
        np.testing.assert_allclose(c, [0., 1., 0.], atol=1e-14)
        np.testing.assert_allclose(v, [6., 0., 0.], atol=1e-14)
        with self.assertRaises(ValueError):
            hinged(point, chord, base, np.zeros(3), 0., 0.)


if __name__ == "__main__":
    unittest.main()
