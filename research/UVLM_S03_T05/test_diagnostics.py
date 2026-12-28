import unittest

import numpy as np

from cycle_checks import endpoint_defect, harmonic, resolution


class DiagnosticsTest(unittest.TestCase):
    def test_shifted_cosine(self):
        x = np.linspace(0, 1, 129)
        mean, coefficient = harmonic(2 + 3 * x, 4 + 2 * np.cos(2 * np.pi * x + 0.7), x)
        self.assertAlmostEqual(mean, 4)
        self.assertAlmostEqual(coefficient, 2 * np.exp(0.7j))

    def test_reject_clock_reversal(self):
        with self.assertRaises(ValueError):
            harmonic([0, 2, 1, 3], np.ones(4), np.arange(4))

    def test_strict_bounds(self):
        self.assertEqual(resolution(-4, -3), (1, False, False))
        self.assertEqual(resolution(11, 10), (1, True, False))
        self.assertEqual(resolution(12, 11), (1, True, True))
        self.assertEqual(resolution(12, 11, -4), (4, False, False))
        self.assertEqual(resolution(-1, 1), (2, False, False))
        with self.assertRaises(ValueError):
            resolution(1, np.nan)

    def test_endpoint(self):
        step = 0.125
        self.assertAlmostEqual(endpoint_defect(1.5 * step, 2, 3, step), 0)
        self.assertAlmostEqual(endpoint_defect(0, 0, 3, step), step / 2)
        with self.assertRaises(ValueError):
            endpoint_defect(0, 0, 0, 0)
