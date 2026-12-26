"""Synthetic SI regression tests, including parity and power conventions."""

import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
from stepper import Input, shift, transport, ledger, to_body, wrench, Stepper
from panels import pose, forces, rotate
from active import convect, circulation
from fluid import lattice
from numpy.testing import assert_allclose as close


def base():
    z = np.zeros(3)
    p = np.zeros(2)
    return Input(0.0, z, np.eye(3), z, z, z, z, z, z, 1.0, p, p)


class TestInterface(unittest.TestCase):
    def test_clock(self):
        u = base()
        v = replace(u, time=0.1)
        v.validate(u, 0.1)
        for d in [
            dict(time=0.2),
            dict(density=0),
            dict(phase=np.ones(2) * 4),
            dict(R=-np.eye(3)),
            dict(wind=np.full(3, np.nan)),
            dict(omega=np.ones(3)),
            dict(origin=np.ones(3)),
            dict(drive=np.ones(3)),
        ]:
            with self.assertRaises(ValueError):
                replace(v, **d).validate(u, 0.1)

    def test_transport(self):
        v = replace(
            base(),
            omega=np.array([0.0, 0, 2]),
            alpha=np.array([0.0, 1, 0]),
            acceleration=np.ones(3),
        )
        a, b = transport(
            v, np.array([1.0, 0, 0]), np.array([0.0, 1, 0]), np.array([1.0, 0, 0])
        )
        close(a, [-7, 1, 0])
        close(b, [0, 3, 0])

    def test_wrench(self):
        r = np.array([[2.0, 1, 0], [0, 0, 1.0]])
        f = np.array([[0.0, 1, 0], [1.0, 2, 0]])
        d = np.array([1, 0, 1])
        close(shift(wrench(r, f), d), wrench(r - d, f))
        T = np.diag([1, -1, 1])
        close(to_body(wrench(r, f)[None], T)[0], wrench(r @ T, f @ T))

    def test_gravity_and_constraints(self):
        w = NS(M=np.ones((2, 6)), free=np.zeros((2, 6), bool), roots=[0, 1])
        p = NS(T=[np.eye(3)], origin=np.zeros((1, 3)))
        x = np.zeros((2, 3))
        z = np.zeros((2, 6))
        u = replace(base(), gravity=np.array([0, 0, -2.0]))

        def load(u):
            return ledger(w, p, 0, u, x, z, z, x, z)[1]

        close(load(base())["roots"], 0)
        close(load(u)["roots"][:, 2], -2.0)
        w.free[1, 2] = True
        close(load(u)["constraint"][2], 2.0)
        close(load(u)["balance"], 0)

    def test_joint(self):
        span = np.array([0.0, -1.0, 0.0])
        x = np.array([2.0, 0.0, 0])
        p, v = pose(x, 0, span, np.pi / 2, 2.0)
        close(p, [0, 0, 2], atol=1e-12)
        close(v, [-4, 0, 0], atol=1e-12)
        chord = rotate(x / 2, span, -0.2)
        f, angle, q = forces(
            np.array([[1.0, 4.0, 0]]), x, span, chord, 1.0, 2.0, 1.0, 0.0, 0.0, 0.1
        )
        close(q, 1.0)
        close(angle, 0.2)
        close(f, [[0, 0, 0.1, 0, -0.2, 0]], atol=1e-12)

    def test_active(self):
        c = NS(flow=np.array([1.0, 0, 0]), dt=0.1, ns=1, chord=1.0)
        grid = np.zeros((2, 4, 2, 3))
        grid[:, :, :, 0] = np.arange(4)[None, :, None]
        g = np.zeros((3, 2, 1))
        for h in (1, 2, 4):
            nxt = convect(grid, g, None, c, 2, 3, h, lambda x, b: x * 0)
            close(nxt, grid + 0.1 * c.flow)
        with self.assertRaises(ValueError):
            convect(grid, g, None, c, 3, 2, 1, None)

    def test_uniform(self):
        c = NS(flow=np.array([1.0, 0, 0]), dt=0.1, ns=1, nc=1, chord=1.0, nu=1e-5)
        x = np.array(
            [[[a, b, 0.0] for a in (0, 1) for b in span] for span in [(1, 2), (-2, -1)]]
        )
        s = lattice(x, x, c)
        p = s.points[4]
        gamma, r = circulation(c, p, p, s.normal, s.corners, p * 0)
        close(gamma, 0)
        close(r, 0)

    def test_restore(self):
        c = NS(nc=1, ns=1, dt=0.1)
        h = NS(
            grid=np.zeros((2, 4, 2, 3)),
            release=np.zeros((4, 2, 1)),
            gamma=np.zeros(2),
            surface=np.zeros(3),
            points=np.zeros(3),
        )
        state = NS(history=h, wings=[{}, {}], input=base())
        model = Stepper(NS(c=c), None, None, state, [[0, 0, 0]])
        h.grid += 1
        close(model.snapshot().history.grid, 0)
        with self.assertRaises(ValueError):
            model.step(base())
        h.gamma += 1
        with self.assertRaises(ArithmeticError):
            model.restore(state)
        close(model.snapshot().history.gamma, 0)
