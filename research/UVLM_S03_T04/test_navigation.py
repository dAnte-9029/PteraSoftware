import unittest

import numpy as np

from navigation import horizontal_angles, sideslip


class NavigationTests(unittest.TestCase):
    def test_independent_crossings(self):
        angle = np.deg2rad([170, 190])
        c, s = np.cos(angle), np.sin(angle)
        rotations = np.array([[[a, -b, 0], [b, a, 0], [0, 0, 1]]
                              for a, b in zip(c, s)])
        heading, track = horizontal_angles(rotations, np.column_stack((c, -s, s)))
        np.testing.assert_allclose(heading, angle)
        np.testing.assert_allclose(track, -angle)

    def test_air_vector(self):
        np.testing.assert_allclose(sideslip([[3, -5, 4], [0, 5, 5]]),
                                   [-np.pi / 4, np.pi / 4])

    def test_singular_samples(self):
        with self.assertRaises(ValueError):
            horizontal_angles(np.eye(3)[None], [[0, 0, 1]])
        with self.assertRaises(ValueError):
            sideslip([0, 0, 0])
