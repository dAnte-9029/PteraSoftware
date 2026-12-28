import unittest

from window_checks import grade, ratio_pair


class TestWindowChecks(unittest.TestCase):
    def test_strict_thresholds(self):
        self.assertEqual(grade(-12, -10, 1), 3)
        self.assertEqual(grade(3, 7, 1), 0)
        self.assertEqual(grade(-12, 12, 1), 0)
        self.assertEqual(grade(11, 12, 1), 10)

    def test_unresolved_denominator(self):
        for d in [(0, 0, 0), (-7, 7, 1), (3, 8, 1)]:
            self.assertIsNone(ratio_pair((5, 6, 1), d))

    def test_corners_and_grid(self):
        a, b, u = ratio_pair((2, 2, 1), (-5, -5, 1))
        self.assertEqual((a, b), (-0.4, -0.4))
        self.assertAlmostEqual(u, 0.35)
        self.assertEqual(ratio_pair((2, 6, 0), (4, 4, 0)), (0.5, 1.5, 1))

    def test_bad_scale(self):
        for error in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                grade(1, 1, error)
