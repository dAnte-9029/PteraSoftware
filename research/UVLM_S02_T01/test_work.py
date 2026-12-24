"""Independent synthetic checks with no archived geometry."""

import unittest
import numpy as np
from research.A2_5.transfer import stencil, instantaneous, work
from .work import split, push, pull, dot, check, bdf
from .report import measure


class Tests(unittest.TestCase):
    def setUp(self):
        self.maps = [stencil(np.eye(4), 1, cold) for cold in (False, True)]
        self.rng = np.random.default_rng(14)

    def test_rigid_and_mirror(self):
        x = self.rng.normal(size=(3, 4, 3))
        w = self.rng.normal(size=(3, 3))
        v = np.cross(w[:, None], x)
        d, r = split(x, v, w)
        check(r, 0)
        m = np.diag([1, -1, 1])
        check(split(x @ m, v @ m, -w @ m)[0], d @ m)
        f = self.rng.normal(size=x.shape)
        check(dot(f @ m, v @ m), dot(f, d))
        check(bdf(np.arange(4.0) ** 2, 1), [4, 6])

    def test_deformation_history(self):
        v = self.rng.normal(size=(3, 4, 3))
        old = v[[0, 0, 1]]
        d, r = split(v, v, np.zeros((3, 3)))
        check(d, 0)
        check(r, v)
        f = self.rng.normal(size=(3, 5, 3))
        a, b = pull(self.maps, f)
        check(b[0], 0)
        check(dot(f, push(self.maps, r, old)), dot(a, r) + dot(b, old))
        u = push(self.maps, v, old)
        check(u[0, 3], v[0, 2:].mean(0))
        check(u[1, 3], (0.75 * v[1, 2:] + 0.25 * v[0, 2:]).mean(0))

    def test_couple(self):
        x = np.array([[0.0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]])
        old = x + [0.2, 0, 0]
        f = np.zeros((5, 3))
        f[1, 2] = 1
        f[3, 2] = -1
        wind = np.array([0.3, 0, 0])
        w = np.array([0, 1.0, 0])
        v = np.cross(w, x)
        u = np.cross(2 * w, old)
        load = instantaneous(self.maps[0], f, x, old, wind)
        check(load[0].sum(0), 0)
        self.assertGreater(np.linalg.norm(load[1]), 0)
        a, b, g = self.maps[0]
        check(work(load, v, w, x, old, u, np.zeros(3), wind), dot(f, a @ v + b @ u))
        check(
            np.cross(a @ x + b @ old + g * wind, f).sum(0),
            np.cross(x, load[0]).sum(0) + load[1],
        )

    def test_exchange(self):
        s = measure((-1.0) ** np.arange(13), 1.0)
        check(
            [s["positive"], s["negative"], s["integral"], s["absolute"]], [3, -3, 0, 6]
        )
