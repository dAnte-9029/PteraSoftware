"""Synthetic tests for actual surface signs and rates."""

import unittest

import numpy as np

from differential import channels, surfaces
from motion import hinged


class DifferentialTests(unittest.TestCase):
    def test_inverse_and_swap(self):
        for left, right in ((0., 0.), (.25, 0.), (0., -.125), (.5, -.5)):
            common, diff = channels(left, right)
            self.assertEqual(surfaces(common, diff), (left, right))
            self.assertEqual(surfaces(common, -diff), (right, left))

    def test_trailing_edges_and_roll(self):
        # Aft, right, up axes. Forward roll projects onto negative x.
        points = np.array([[2., -3., 0.], [2., 3., 0.]])
        pos, chord, velocity = hinged(
            points, np.array([1., 0., 0.]), np.zeros(3),
            [0., -1., 0.], surfaces(0., .2), surfaces(0., .4)
        )
        for vectors in (pos, chord, velocity):
            self.assertGreater(vectors[0, 2], 0.)
            self.assertAlmostEqual(vectors[0, 2], -vectors[1, 2])
        loads = [[0., 0., -2.], [0., 0., 2.]]
        self.assertAlmostEqual(-np.cross(pos, loads)[:, 0].sum(), -12.)


if __name__ == "__main__":
    unittest.main()
