"""Manufactured wind axes, release and transfer on the synthetic fixture."""

import unittest

import numpy as np
from incidence import frame
from fluid import Flow, lattice
from march import independent
from test_feedback import fixture


class Incidence(unittest.TestCase):
    def test_axes(self):
        np.testing.assert_array_equal(frame(0), np.eye(3))
        for angle in [-13.0, 17.0]:
            r = frame(angle)
            np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-15)
            self.assertAlmostEqual(np.linalg.det(r), 1.0)
            f = [-7.0, 0.0, 11.0] @ r
            np.testing.assert_allclose(f @ r.T, [-7.0, 0.0, 11.0], atol=1e-14)
            self.assertEqual(np.sign(r[0, 2]), np.sign(angle))

    def test_oblique_wake(self):
        for angle in [-4.0, 4.0]:
            w, p, h = fixture()
            c = p.c
            c.flow = np.linalg.norm(c.flow) * frame(angle)[0]
            old = h.surface
            init = lattice(old, old, c)
            h.points = init.points
            h.grid = (
                init.edge[:, None]
                + np.arange(len(h.release))[None, :, None, None] * c.flow * c.dt
            )
            flow = Flow(c, h)
            s = flow.solve(old, True)
            s.surface = old
            flow.audit(s)
            independent(h, s, flow, p)
            np.testing.assert_allclose(flow.grid[:, 1:], h.grid + c.flow * c.dt)
            np.testing.assert_allclose(s.edge, old[:, -c.ns - 1 :] + c.flow * c.dt / 4)
            f = s.F.sum((0, 1))
            self.assertGreater((f @ frame(angle)[2]) * angle, 0.0)
            s.load = p.wrench(w.x, s, True)
            v = np.cross([0.5, -0.1, 0.8], w.x)
            p.powers(s, w.x, w.x, v, v)
            self.assertLess(s.diag["workError"], 1e-12)
