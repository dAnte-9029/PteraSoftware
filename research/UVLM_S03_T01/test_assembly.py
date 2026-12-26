"""Run using python -m unittest in the structural environment."""

import unittest
import numpy as np
from numpy import cross
import assembly as a
from panels import pose, rotate


def check(x, y):
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-9)


class Tests(unittest.TestCase):
    def test_offset(self):
        arm = np.array([2.0, 0.0, 0.0])
        f = np.array([[0.0, 3.0, 0.0]])
        root = a.total(arm[None], f)
        check(root, [0, 3, 0, 0, 0, 6])
        check(a.about(root, arm), [0, 3, 0, 0, 0, 0])
        self.assertGreater(abs(a.about(root, -arm)[5] - 6), 1.0)
        couple = a.total(np.array([arm, -arm]), np.vstack([f, -f]))
        check(a.about(couple, f[0]), [0, 0, 0, 0, 0, 12])
        T = np.diag([1, -1, 1])
        check(a.components(root, T), a.total(arm[None] @ T, f @ T))

    def test_freefall(self):
        x = np.array([[1.0, 2.0, 3.0], [-1.0, 3.0, 0.0]])
        m = np.array([1.0, 2.0])
        J = np.array([np.eye(3), np.eye(3)])
        M, c, io, I = a.combine(m, x, J)
        g = np.array([1.0, 2.0, -9.0])
        z = np.zeros(3)
        weight = a.total(x, m[:, None] * g)
        check(a.about(weight, c)[3:], 0.0)
        D, _, _ = a.rigid(M, c, I, z, z, g, z)
        for X in a.paths(D, weight, 0, D, 0):
            check(X, 0)
        check(io, I + a.parallel(M, c))
        R = np.stack([np.eye(3), np.diag([-1, -1, 1])])
        check(
            a.install(m, x, J, x, R)[1],
            np.average(x + np.einsum("nij,nj->ni", R, x), 0, weights=m),
        )

    def test_transport(self):
        # At t=0 the origin moves along x, acceleration along y.
        v = np.array([3.0, 0.0, 0.0])
        w = np.array([0.0, 0.0, 2.0])
        acc = np.array([0.0, 1.0, 0.0])
        alpha = np.array([0.0, 0.0, 1.0])
        r = np.array([[2.0, 0.0, 0.0]])
        I = np.diag([3.0, 4.0, 5.0])
        z = np.zeros((1, 6))
        kin = a.absolute(r, z, z, v, w, acc, alpha)
        check(kin[0], [[3.0, 4.0, 0.0]])
        check(kin[2], [[-8.0, 3.0, 0.0]])
        D, P, K = a.cloud(np.ones(1), I[None], r, *kin)
        check(D, [-8, 3, 0, 0, 0, 11])
        check(a.rate(D, v, P), [-8, 3, 0, 0, 0, -1])
        self.assertGreater(abs(D[5] + 1), 10)
        check(K, 22.5)
        check(a.work(D, v, w), -2.0)
        # extra radial sliding and relative axial spin
        z[0, [0, 3]] = 1
        kin = a.absolute(r, z, np.zeros_like(z), v, w, acc, alpha)
        check(kin[2], [[-8.0, 7.0, 0.0]])
        check(kin[3], [[0.0, 2.0, 1.0]])

    def test_hinge(self):
        axis = np.array([0.0, 0.0, 1.0])
        x, v = pose(np.array([2.0, 0.0, 0.0]), np.zeros(3), axis, np.pi / 2, 3.0)
        check(x, [0, 2, 0])
        check(v, [-6, 0, 0])
        check(rotate(x, axis, -np.pi / 2), [2, 0, 0])


class Whole(unittest.TestCase):
    def test_trial(self):
        from types import SimpleNamespace as S
        from candidate import Configuration, advance
        from prescribed import Window

        class Stub:
            def __init__(self):
                self.port = S(
                    c=S(dt=1.0, ns=1, nc=1),
                    T=np.array([np.eye(3), np.diag([1.0, -1.0, 1.0])]),
                    origin=np.zeros((2, 3)),
                )
                self.wing = S(
                    m=np.ones(1), j=np.ones(1), M=np.ones((1, 6)), roots=[0], free=[]
                )
                self.probes = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
                self.state = S(history=S(release=[0]))

            def snapshot(self):
                from copy import deepcopy

                return deepcopy(self.state)

            def restore(self, state):
                self.state = state

            def step(self, u):
                self.state.history.release.append(1)
                roots = np.array(
                    [
                        [[0.0, 0.0, -1.0, -1.0, 0.0, 0.0]],
                        [[0.0, 0.0, -1.0, 1.0, 0.0, 0.0]],
                    ]
                )
                return dict(
                    induced=np.zeros((2, 3)),
                    wing=dict(
                        x=np.array([[[0.0, 1.0, 0.0]]] * 2),
                        vel=np.zeros((2, 1, 6)),
                        acc=np.zeros((2, 1, 6)),
                        roots=roots,
                        drivePower=np.zeros(2),
                        airPower=np.zeros(2),
                    ),
                )

        model = Stub()
        cfg = Configuration(
            np.ones(1),
            np.zeros((1, 3)),
            np.eye(3)[None],
            np.zeros((1, 3)),
            np.ones(3),
            np.array([0]),
            np.array([[0.0, 1.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0]]),
            np.ones(1),
            np.ones(1),
            np.ones(1),
            np.ones(1),
            np.ones(1),
        )
        window = Window(model, cfg, 0)
        z = np.zeros(3)
        u = S(
            velocity=z,
            origin=z,
            omega=z,
            alpha=z,
            acceleration=z,
            wind=z,
            gravity=np.array([0.0, 0.0, -1.0]),
            R=np.eye(3),
            density=1.0,
        )

        def panels():
            return np.zeros((1, 3)), np.zeros((1, 3))

        for accept in [False, True]:
            _, out = advance(window, cfg, u, 1, panels, lambda d: accept)
            check(out["support"], [0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
            check(out["independent"], out["support"])
            check(out["power"], 0.0)
            self.assertEqual(len(model.state.history.release), 1 + accept)
            self.assertEqual(window.controls, int(accept))
        saved = window.snapshot()
        model.probes = model.probes[::-1]
        with self.assertRaises(ValueError):
            window.restore(saved)


if __name__ == "__main__":
    unittest.main()
