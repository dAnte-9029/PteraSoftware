"""Tests using only the fictional A1 example and a manufactured warm state."""

import io, json, unittest
from pathlib import Path
import numpy as np
from interface import panels
from model import Wing, ry
from transfer import stencil
from march import restore, independent
from coupling import Port, advance
from fluid import S, lattice, Flow, batch, peak


def fixture():
    a = json.loads(Path("../A1/example.json").read_text())
    a.update(front=0.003, ball=0.0004, bond=1.7, tau=0.0004, C=12100.0)
    w = Wing(a, 0.08, True)
    w.equilibrate()
    c = S(
        ns=5, nc=3, dt=0.001, flow=np.array([5.0, 0, 0]), rho=1.0, nu=1.5e-5, chord=0.14
    )
    H, f, _ = panels(a, dict(x=w.X, tr=w.tr), c.ns, c.nc)
    ids = np.arange(H.shape[0]).reshape(-1, c.ns + 1)
    z = dict(
        H=H.toarray(),
        faces=f,
        originG=np.array([[0, 0.045, 0], [0, -0.045, 0]]),
        rowToG=np.array([[[0, s, 0], [1, 0, 0], [0, 0, -1]] for s in [1, -1]]),
        order=np.stack([ids.ravel(), ids[:, ::-1].ravel()]),
    )
    for j, order in enumerate(z["order"]):
        for k, t in zip("ABG", stencil(z["H"][order], c.ns)):
            z[k + str(j) + "0"] = t
    port = Port(c, z)
    x = port.surface(w.x)
    s = lattice(x, x, c)
    grid = s.edge[:, None] + np.arange(6)[None, :, None, None] * c.flow * c.dt
    h = S(
        points=s.points,
        surface=x,
        x=w.x,
        vel=w.vel,
        gamma=np.zeros(2 * c.ns * c.nc),
        release=np.zeros((6, 2, c.ns)),
        grid=grid,
    )
    return w, port, h


class Tests(unittest.TestCase):
    def test_bent_layers_and_rigid_wrench(self):
        w, p, h = fixture()
        x = w.x @ ry(0.31)
        x[:, 2] += x[:, 0] ** 2 * (0.1 + x[:, 1])
        s = lattice(p.surface(x), h.surface, p.c)
        rng = np.random.default_rng(43)
        s.F = rng.normal(size=(s.points.shape[1], 5, 3))
        s.diag = {}
        s.load = p.wrench(x, s, True)
        self.assertGreater(peak(s.corr), 1.0e-4)
        a, b, _ = p.maps[0]
        f = s.F[: len(a) // 5].reshape(-1, 3) @ p.T[0].T
        omega = np.array([1.0, 2.0, -0.3])
        u = np.cross(omega, x) + [0.1, 0.2, 0.4]
        pt = (
            s.points[:, : len(f) // 5].transpose(1, 0, 2).reshape(-1, 3) - p.origin[0]
        ) @ p.T[0].T
        self.assertAlmostEqual(
            (s.load * u).sum(),
            (f * (np.cross(omega, pt) + [0.1, 0.2, 0.4])).sum(),
            places=11,
        )
        self.assertGreater(peak(b.T @ f), 1.0e-4)
        p.powers(s, x, h.x, u, rng.normal(size=x.shape))
        self.assertLess(s.diag["workError"], 1e-12)
        self.assertGreater(abs(s.diag["historyPower"]), 1e-5)

    def test_joint_solution(self):
        w, p, h = fixture()
        flow = Flow(p.c, h)
        x = p.surface(w.x @ ry(0.0006))
        s = flow.solve(x, True)
        s.surface = x
        flow.audit(s)
        independent(h, s, flow, p)
        self.assertGreater(peak(s.F[:, 4]), 0.001)
        np.testing.assert_allclose(
            s.F[:, 4], -p.c.rho * s.normal * (s.area * s.gamma / p.c.dt)[:, None]
        )
        self.assertLess(s.diag["mirror"], 1.0e-7)
        with self.assertRaises(FloatingPointError):
            batch(
                np.zeros((1, 3)), np.array([[0.0, 0, 0, 1, 0, 0, 1, 0.01]]).T.copy(), 1
            )

    def test_reject_retry_restart(self):
        w, p, h = fixture()
        old = w.save()
        frozen = {k: v.copy() for k, v in vars(h).items()}
        with self.assertRaises(RuntimeError):
            advance(w, p, h, 0.0001, limit=1)
        for k, x in old.items():
            np.testing.assert_array_equal(x, w.save()[k])
        for k, x in frozen.items():
            np.testing.assert_array_equal(x, getattr(h, k))
        flow, s, _, trace = advance(w, p, h, 0.0001)
        self.assertTrue(trace[-1, 1])
        self.assertLess(trace[-1, 0], 1e-7)
        state = dict(
            **w.save(),
            surface=p.surface(w.x),
            gamma=s.gamma,
            points=s.points,
            edge=s.edge,
            release=s.release,
            shift=p.c.flow * p.c.dt,
        )
        buf = io.BytesIO()
        np.savez(buf, **state)
        from march import commit

        live = commit(h, state)
        np.testing.assert_array_equal(live.grid, flow.grid)
        _, ref, _, _ = advance(w, p, live, 0.0002)
        buf.seek(0)
        with np.load(buf) as z:
            recovered = restore(w, h, z)
        _, test, _, _ = advance(w, p, recovered, 0.0002)
        for k in ["F", "gamma", "points", "release"]:
            np.testing.assert_allclose(
                getattr(ref, k), getattr(test, k), atol=1e-11, rtol=0
            )


if __name__ == "__main__":
    unittest.main()
