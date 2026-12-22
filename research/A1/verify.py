"""Independent analytic checks on completed archives. No production re-solve."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.spatial.transform import Rotation
from fem import gradients, assemble, beam, section
from interface import panels, wrench, reaction, Stepper, weights
from wing import motion, phase, drive


def patch(N):
    # Simply supported unit square, T=rhoA=1, uniform triangulation
    x = np.indices((N + 1, N + 1)).reshape(2, -1).T / N
    i = np.arange(len(x)).reshape(N + 1, N + 1)[:-1, :-1].ravel()
    t = np.vstack(
        (np.array([i, i + N + 1, i + 1]).T, np.array([i + 1, i + N + 1, i + N + 2]).T)
    )
    area, g = gradients(x, t)
    k = assemble(len(x), t, area[:, None, None] * (g.transpose(0, 2, 1) @ g))
    interior = np.flatnonzero(((x > 0) & (x < 1)).all(1))
    lam = eigsh(
        k[interior][:, interior] * N * N, k=1, sigma=0, return_eigenvectors=False
    )[0]
    return np.sqrt(lam / 2) / np.pi - 1


def verify(folder):
    with np.load(folder / "S3_20.npz") as z:
        d = dict(z)
    c = json.loads(str(d["config"]))
    s = json.loads(str(d["summary"]))
    x = d["x"]
    m = d["m"]
    tr = d["tr"]
    rng = np.random.default_rng(111)
    out = {}
    for pair in c["section"]:
        A, I = section(pair)
        L = 0.37
        k = beam(L, c["E"], I, 2 * c["G"] * I, c["E"] * A, True)
        u = np.r_[np.zeros(3), np.linalg.solve(k[3:, 3:], [1, 1, 0])]
        np.testing.assert_allclose((k @ u)[:3], [-1, -1, L], atol=1e-11)
        np.testing.assert_allclose(
            u[:5][3:], [L**3 / (3 * c["E"] * I), L / (2 * c["G"] * I)], rtol=1.0e-12
        )
    out["membrane_rel"] = [patch(i) for i in (8, 16, 32, 64)]
    assert abs(out["membrane_rel"][-1]) < 0.0002
    # Closed form polygon area and component line/areal mass
    edge = np.array(c["edge"])
    area = np.trapezoid(edge[:, 1], edge[:, 0])
    np.testing.assert_allclose(s["area"], area)
    rods = sum(
        l * (section(c["section"][min(2, i)])[0] * c["rho"] + c["tape"])
        for i, l in enumerate(s["lengths"])
    )
    np.testing.assert_allclose(
        m.sum(), rods + area * c["cloth"] + 2 * c["mount"] + 9 * c["joint"]
    )
    expected = 9.81 * m.sum() * np.array([1, s["cg"][1], -s["cg"][0]])
    out["tangent_unbalance"] = (s["balance"] - expected).tolist()
    assert abs(out["tangent_unbalance"][0]) < 2e-7
    np.testing.assert_allclose(
        reaction(x, m, x * 0, np.outer(m, [0, 0, -9.81]), np.zeros(3))[1][:2],
        -expected[1:],
        atol=1e-12,
    )
    assert np.max(abs(d["modes"][d["roots"]])) == 0 and s["residual"] < 1e-6
    for i in d["joints"]:
        assert np.sum(d["edges"] == i) in (3, 4)
    # Compare derivatives by differencing positions only
    rate = 2 * np.pi * 5
    dt = 3e-6
    out["stroke_deg"] = np.rad2deg(drive(c, np.pi / 2)[0])
    assert np.isclose(phase(c, c["ratio"] * c["counts"], 0), 2 * np.pi)
    err = np.zeros(3)
    for q in np.linspace(0, 2 * np.pi, 65):

        def at(t):
            return motion(c, x, q + rate * t + 2 * t * t, rate + 4 * t, 4.0)

        p, v, a, R, *_ = at(0)
        y = at(dt)[0]
        z = at(-dt)[0]
        left = motion(c, x, q, rate, 4.0, -1)
        for r, l in zip([p, v, a], left[:3]):
            np.testing.assert_allclose(r * [1, -1, 1], l, atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1) and np.isclose(np.linalg.det(left[3]), 1)
        norm = lambda x: np.linalg.norm(x[tr[:, 1]] - x[tr[:, 0]], axis=1)
        err = np.maximum(
            err,
            [
                abs((y - z) / (2 * dt) - v).max(),
                abs((y + z - 2 * p) / dt**2 - a).max(),
                abs(norm(p) / norm(x) - 1).max(),
            ],
        )
        for l, r in zip(at(0), motion(c, x, q + 2 * np.pi, rate, 4.0)):
            np.testing.assert_allclose(l, r, atol=1e-10)
    out["v_a_strain"] = err.tolist()
    assert np.all(err < [1e-6, 0.001, 1e-10])
    assert at(0)[1][x[:, 0].argmax(), 2] < 0
    # Composed rigid body and frame acceleration against independent time samples.
    O = np.array([0.7, -1.0, 0.6])
    V = np.array([1.0, 2.0, 3.0])
    A = np.array([2.0, -0.1, 1.0])

    def composed(t):
        body = (
            Rotation.from_rotvec(O * t).as_matrix(),
            V * t + 0.5 * A * t * t,
            V + A * t,
            A,
            O,
            0 * O,
        )
        return motion(c, x, 0.3 + rate * t, rate, body=body)

    p, v, a, *_ = composed(0)
    y = composed(dt)[0]
    z = composed(-dt)[0]
    out["body_err"] = [
        abs((y - z) / (2 * dt) - v).max(),
        abs((y + z - 2 * p) / dt**2 - a).max(),
    ]
    assert np.all(np.array(out["body_err"]) < [1.0e-6, 0.001])
    with np.load(folder / "spring1000000.0.npz") as stiff:
        np.testing.assert_allclose(d["hz"][:3], stiff["hz"][:3], rtol=1.0e-5)
    with np.load(folder / "S1_20.npz") as bare:
        stats = json.loads(str(bare["summary"]))
        np.testing.assert_allclose(
            stats["balance"],
            9.81 * stats["mass"] * np.array([1, stats["cg"][1], -stats["cg"][0]]),
            atol=1.0e-7,
        )
    for q in [np.pi / 2, 3 * np.pi / 2]:
        assert abs(drive(c, q, rate)[1]) < 1e-10

    for side in [-1, 1]:
        H, faces, P = panels(c, d, side=side)
        p, v, a, *_ = motion(
            c, x + [0, 0, 1] * d["static"][:, None], 0.7, rate, side=side
        )
        verts = H @ p
        b = verts[faces]
        assert (np.cross(b[:, 1] - b[:, 0], b[:, 3] - b[:, 0])[:, 2] < 0).all()
        f = rng.normal(size=(P.shape[0], 3))
        ref = rng.normal(size=3)
        forces = P.T @ f
        test = rng.normal(size=p.shape)
        err = np.abs(np.array(wrench(P @ p, f, ref)) - wrench(p, forces, ref)).max(1)
        work = abs((f * (P @ test)).sum() - (forces * test).sum())
        assert max(*err, work) < 1e-10
        out["transfer" + str(side)] = [*err, work]
        np.testing.assert_allclose(
            reaction(p, m, a, forces, ref)[0], f.sum(0) - m @ a, atol=1.0e-11
        )
        out["root_FM" + str(side)] = np.array(reaction(p, m, a, 0.0, ref * 0)).tolist()
    step = Stepper(d, 0.001, c["zeta"])
    step.step(m)
    snap = step.save()
    old = step.step(m)
    step.reset(snap)
    assert np.array_equal(old, step.step(m))
    step.reset()
    assert not np.any(step.save())
    # Shape tracking by interpolation on material coordinates
    with np.load(folder / "S3_10.npz") as fine:
        a = weights(fine["x"][:, :2], fine["tr"], x[:, :2]) @ fine["modes"]
        b = d["modes"]
        mac = ((b.T * m) @ a) ** 2 / np.outer(m @ (b * b), m @ (a * a))
        out["MAC20to10"] = mac[:5, :6].round(5).tolist()
    out["mode_peaks"] = [
        x[i].tolist() for i in np.argmax(abs(d["modes"][:, :6]), axis=0)
    ]
    out["modal_fraction"] = (
        ((m * x[:, 0]) @ d["modes"]) ** 2 / (m @ x[:, 0] ** 2)
    ).tolist()
    return out


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]))))
