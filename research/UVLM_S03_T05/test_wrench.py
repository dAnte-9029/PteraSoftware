import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from wrench import difference, rotate, shift


class WrenchTests(unittest.TestCase):
    def test_translation_and_rotation(self):
        load = [3, 0, 0, 0, 0, 1]
        moved = shift(load, [0, 2, 0])
        r = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        assert_allclose(rotate(r, moved), [0, 0, -3, 7, 0, 0], atol=1e-14)

    def test_moving_points(self):
        rng = np.random.default_rng(40)

        def sample():
            r = Rotation.from_rotvec(rng.normal(size=(8, 3))).as_matrix()
            return r[:, None], rng.normal(size=(8, 4, 6)), rng.normal(size=(8, 1, 3))

        def world(case):
            r, f, c = case
            return rotate(r, shift(f, c))

        a, b = sample(), sample()
        assert_allclose(difference(a, a), 0)
        assert_allclose(sum(difference(a, b)), world(a) - world(b), atol=1e-14)
        assert_allclose(difference(a, b)[2][..., :3], 0)
        assert_allclose(sum(difference(a, b)), -sum(difference(b, a)))

    def test_internal_pair(self):
        f = np.arange(6.0)
        c = np.array([1, 3, 2])
        d = np.array([2, 1, 4])
        assert_allclose(shift(f, c) + shift(-shift(f, d), c - d), 0)
