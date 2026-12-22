import sys, json
import numpy as np
from model import Wing
from model import exp
import frame2
from port import Port
from check import tangent, cantilever


def verify(c):
    c = dict(c, tau=0.0)
    w = Wing(c, 0.08, False)
    tangent(w)
    hz, modes = w.modes()
    tip = w.X[:, 0].argmax()
    a = np.zeros_like(w.M)
    a[w.free] = modes[:, 0]
    a *= 1.0e-5 / abs(a[tip, 2])
    w.x += a[:, :3]
    w.r = exp(a[:, 3:]) @ w.r
    dt = 1 / (180 * hz[0])
    E = []
    x = []
    for i in range(540):
        o = w.step(dt, 0.0, tol=2.0e-8)
        E.append(o["U"] + o["energy"])
        x.append(w.x[tip, 2])
    ix = np.where(np.diff(np.sign(x)))[0]
    t = (ix - np.array(x)[ix] / np.diff(x)[ix]) * dt
    freq = 0.5 / np.mean(np.diff(t))
    print("free", freq, hz[0], "relative energy drift", np.ptp(E) / np.mean(E))
    assert abs(freq / hz[0] - 1) < 0.002 and np.ptp(E) / np.mean(E) < 0.01
    w = Wing(c, 0.055, True)
    tangent(w)
    print("pre", w.equilibrate())
    port = Port(w)
    rng = np.random.default_rng(54)
    f = rng.normal(size=(port.P.shape[0], 3)) * 0.0001
    state = w.save()
    dt = 0.0005
    Q = exp([0.0001, 0.0001, 0.0001])
    p = np.array([0.000001, 0.000002, 0.0])
    y = port.advance(dt, 0.0001, f, (Q, p))
    V, U, faces = port.surface()
    r = port.P @ w.x
    F = port.P.T @ f
    v = rng.normal(size=w.X.shape)
    err = [
        abs(F.sum(0) - f.sum(0)).max(),
        abs(np.cross(r - p, f).sum(0) - np.cross(w.x - p, F).sum(0)).max(),
        abs(np.sum(f * (port.P @ v)) - np.sum(v * F)),
    ]
    print("transfer", err)
    assert max(err) < 1e-11
    w.restore(state)
    assert np.array_equal(port.advance(dt, 0.0001, f, (Q, p)), y)
    print("rollback OK")
    # Static film tangent in slack, wrinkled and biaxial states.
    tr = np.array([[0, 1, 2]], np.int32)
    B = np.array([[0.5, -1, 1, 0, -1, 0, 1]])
    for ratio in [0.9, 1.1]:
        x = np.array([[0.0, 0, 0], [ratio, 0, 0], [0, 0.85, 0]])
        G, H, n = frame2.film(x, tr, B, 200.0, 0.0)
        assert np.allclose(n[0, 1:3], [0, max(0, (ratio * ratio - 1) * 100)])
        assert np.linalg.eigvalsh(H.reshape(9, 9)).min() > -1e-9


if __name__ == "__main__":
    cantilever()
    verify(json.load(open(sys.argv[1])))
