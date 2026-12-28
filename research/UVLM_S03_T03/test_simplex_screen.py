import unittest

import numpy as np

from simplex_screen import screen


class TestScreen(unittest.TestCase):
    def test_fixed_simplex(self):
        vertices = np.eye(3)
        z = screen(vertices, vertices, [1, 2, 3])
        np.testing.assert_allclose(z.weights, np.arange(1, 4) / 6)
        self.assertAlmostEqual(z.upper, 1 / 6)
        self.assertAlmostEqual(z.lower, z.upper)

    def test_common_fraction(self):
        # At any common t, two components pin the first weight and t.
        # Independent endpoint weights could spuriously reach the origin.
        a = [[1, -1, 1], [-1, -1, 0]]
        b = [[1, 1, 0], [-1, 1, 1]]
        z = screen(a, b, np.ones(3))
        self.assertAlmostEqual(z.upper, np.sqrt(2) - 1, places=6)
        self.assertLessEqual(z.upper - z.lower, 1e-7)
        rows = np.array(a) + z.fraction * np.subtract(b, a)
        np.testing.assert_allclose(z.weights @ rows, z.residual)

    def test_improvement(self):
        z = screen([[-2, 4]], [[2, -4]], [1, 2], [1, 2])
        self.assertAlmostEqual(z.upper, -1)
        self.assertAlmostEqual(z.fraction, 0.5)

    def test_invalid(self):
        for scale in ([0], [-1], [np.nan], [1, 1]):
            with self.assertRaises(ValueError):
                screen([[0]], [[1]], scale)
        with self.assertRaises(ArithmeticError):
            screen([[0]], [[1]], [1], budget=0)
