import sys
import json
import numpy as np
from model import Wing
from model import exp
from model import section
import frame2


def tangent(w):
    rng = np.random.default_rng(2)
    x = w.X + rng.normal(size=w.x.shape) * 0.001
    r = exp(rng.normal(size=w.x.shape) * 0.1)
    a = rng.normal(size=w.M.shape)
    a[:, :3] *= 0.01
    for dt in [0, 0.001]:
        g, H, o = w.system(x, r, dt)

        def take(h):
            return w.system(x + a[:, :3] * h, exp(a[:, 3:] * h) @ r, dt)

        h = 1e-6
        f, _, p = take(h)
        l, _, m = take(-h)
        z = (f - l) / (2 * h)
        z[:, 3:] -= 0.5 * np.cross(a[:, 3:], g[:, 3:])
        print(
            "grad",
            np.sum(g * a),
            (p["U"] + 0.5 * p["loss"] - m["U"] - 0.5 * m["loss"]) / (2 * h),
            "H",
            np.linalg.norm(z.ravel() - H @ a.ravel()) / np.linalg.norm(z),
        )
        assert np.linalg.norm(z.ravel() - H @ a.ravel()) / np.linalg.norm(z) < 1e-6
        assert np.isclose(
            np.sum(g * a),
            (p["U"] + 0.5 * p["loss"] - m["U"] - 0.5 * m["loss"]) / (2 * h),
            rtol=1e-6,
        )
    Q = exp([0.78, 1.1, -0.4])
    G, K, O = w.system(w.X @ Q.T + [0.4, 0.3, 0.2], Q @ w.r, tension=0)
    print("rigid", O["U"], abs(G).max())
    assert abs(G).max() < 1e-6


def cantilever():
    L = 0.6
    E = 1e11
    G = 5e9
    A, I = section([0.005, 0.003])
    p = np.array([[L, A * E, I * E, 2 * G * I, 1, 0, 0]])
    x = np.array([[0.0, 0, 0], [L, 0, 0]])
    R = np.tile(np.eye(3), (2, 1))
    g, H, o = frame2.beam(x, R, x, R, np.array([[0, 1]], np.int32), p, 0)
    C = np.linalg.inv(H.reshape(12, 12)[6:, 6:])
    rat = np.diag(C) * [
        E * A / L,
        3 * E * I / L**3,
        3 * E * I / L**3,
        2 * G * I / L,
        E * I / L,
        E * I / L,
    ]
    print("compliance", rat)
    assert np.allclose(rat, 1)


if __name__ == "__main__":
    c = json.load(open(sys.argv[1]))
    cantilever()
    w = Wing(c)
    tangent(w)
    w.step(0.001, 0.0001)
    snap = w.save()
    z = w.step(0.001, 0.0004)
    X = w.x.copy()
    w.restore(snap)
    z1 = w.step(0.001, 0.0004, body=(np.eye(3), np.zeros(3)))
    print("restart", np.max(abs(X - w.x)))
    assert np.allclose(X, w.x, atol=1e-10)
    if "film" in sys.argv:
        w = Wing(c, skin=True)
        tangent(w)
        print("equilibrium", w.equilibrate(), w.modes()[0])
