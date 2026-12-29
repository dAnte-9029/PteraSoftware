import unittest

import numpy as np
from scipy.integrate import trapezoid

import offline as calc


class Reductions(unittest.TestCase):
    def test_sign_and_shift(self):
        np.testing.assert_equal(calc.shift([0]*3, [0, 0, 2], [1, 0, 0]), [0, 2, 0])
        self.assertIsNone(calc.interval(-1, -2, 0))
        self.assertEqual(calc.interval(1, -4, 0), (0, .5))

    def test_cut(self):
        x = np.array([3., 1.])
        np.testing.assert_allclose(calc.split_rate([2, 4], x, 1), [2, 4, -2])

    def test_wrap(self):
        t = np.array([0., .4, 1.])
        dt, area = calc.sectors(t, t, t, -.125, 4)
        np.testing.assert_allclose(dt, .25)
        self.assertAlmostEqual(area[0], .125)
        self.assertAlmostEqual(sum(area), trapezoid(t, t))

    def test_complex(self):
        t = np.linspace(0, 1, 65)
        a, b = np.cos(t*2*np.pi), np.sin(t*2*np.pi)
        h = lambda y: calc.harmonic(t, y, t)
        self.assertAlmostEqual(h(a+b), 1-1j)
        self.assertAlmostEqual(h(a+b), h(a)+h(b))

    def test_availability(self):
        np.testing.assert_equal(calc.available([1, 2, 5], 2), [0, 1])

    def test_overlap(self):
        self.assertFalse(calc.disjoint(('x', 0, 2), ('x', 2, 3)))
        self.assertTrue(calc.disjoint(('x', 0, 2), ('y', 1, 3)))
