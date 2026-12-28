import unittest

import numpy as np

from ledger import shift
from section_map import impulse_terms, sections


class Mapping(unittest.TestCase):
    def test_mirrored(self):
        grid = np.zeros((2, 3, 4, 3))
        grid[..., 0] = -np.arange(3)[:, None]
        grid[..., 1] = np.array([-1, 1])[:, None, None] * np.arange(1, 5)
        start, end, quarter, rear, front, back = sections(grid, 6)
        np.testing.assert_allclose((end - start)[:, 1], 0.5)
        np.testing.assert_allclose(quarter[:, 0], -0.5)
        np.testing.assert_allclose(rear[:, 0], -1.5)
        self.assertTrue((np.cross(front - back, end - start)[:, 2] > 0).all())
        # An upward load aft of the origin pitches nose down in FLU.
        self.assertGreater(shift([0, 0, 1, 0, 0, 0], rear[0])[4], 0)

    def test_linear_motion(self):
        rng = np.random.default_rng(7)
        x, v = rng.normal(size=(2, 2, 5, 8, 3))
        initial = x.copy()
        np.testing.assert_allclose(
            np.asarray(sections(x + v, 3)),
            np.asarray(sections(x, 3)) + np.asarray(sections(v, 3)),
            atol=1e-13,
        )
        np.testing.assert_array_equal(x, initial)
        with self.assertRaises(ValueError):
            sections(x[0], 3)

    def test_product(self):
        rng = np.random.default_rng(42)
        g = rng.normal(size=(7, 3))
        a = rng.normal(size=(7, 3, 3))
        np.testing.assert_allclose(sum(impulse_terms(g, a)),
                                   np.diff(g, axis=0)[..., None] * a[1:])
        with self.assertRaises(ValueError):
            impulse_terms(g, a * 0)
