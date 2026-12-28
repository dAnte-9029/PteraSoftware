import unittest
import numpy as np
from ledger import integrate, interactions, nearest_line, shift


class TestLedger(unittest.TestCase):
    def test_transport(self):
        w = [0, 2, 0, 0, 0, 1]
        moved = shift(w, [3, 0, 0])
        self.assertEqual(moved[-1], 7)
        np.testing.assert_equal(shift(moved, [-3, 0, 0]), w)

    def test_time(self):
        t = [0, 1, 4]
        self.assertEqual(integrate(t, t), (8, 2))
        self.assertEqual(integrate(t, t, True)[0], 13)
        with self.assertRaises(ValueError):
            integrate([0, 0], [2, 3])

    def test_line(self):
        self.assertTrue(np.isnan(nearest_line([0, 0], 1, 0)).all())
        np.testing.assert_allclose(nearest_line([3, 4], 5, 1), [.6, .8])

    def test_factorial(self):
        values = [1, 2, 3, 8, 0, 2, 7, 25]
        terms = interactions(values)
        self.assertEqual(terms[3], 4)
        for mask, value in enumerate(values):
            self.assertEqual(sum(x for i, x in enumerate(terms) if i & mask == i), value)
