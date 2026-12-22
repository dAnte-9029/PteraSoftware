"""Independent element bending limit, restart and root impulse checks."""

import json, sys
from pathlib import Path
import numpy as np
import frame2
from model import Wing, exp


def arc(N):
    # A 90-degree arc under pure end moment. Use equal chord and unit EI.
    l = 1.0 / N
    a = np.linspace(0, np.pi / 2, N + 1)
    tangents = (a[1:] + a[:-1]) / 2
    X = np.vstack(
        [
            np.zeros(3),
            np.cumsum(
                np.c_[np.cos(tangents), np.sin(tangents), np.zeros(N)] * l, axis=0
            ),
        ]
    )
    R = exp(np.outer(a, [0.0, 0.0, 1.0])).reshape(-1, 3)
    e = np.c_[np.arange(N), np.arange(N) + 1]
    g, H, v = frame2.beam(
        X, R, X, R, e, np.tile([l, 1e5, 1.0, 0.1, 1.0, 0.0, 0.0], (N, 1)), 0.0
    )
    res = np.zeros((N + 1, 6))
    np.add.at(res, e, g.reshape(N, 2, 6))
    assert abs(res[1:-1]).max() < 1e-7
    return abs(res[-1, 5] / (np.pi / 2) - 1), abs(v[:, 0].sum() / (np.pi**2 / 8) - 1)


def restart(d):
    with np.load(d / "mesh.npz") as m:
        c = json.loads(str(m["c"]))
        w = Wing(c, m["h"] / 1000, bool(m["skin"]), bool(m["fixed"]))
        assert np.allclose(w.M, m["M"], rtol=0, atol=1e-14)
        dt = float(m["dt"])
    with np.load(d / "09.npz") as z:
        w.restore({k: z[k] for k in w.save()})
    with np.load(d / "10.npz") as z:
        o = w.step(dt, z["beta"][0])
        err = abs(w.x - z["Xt"][0]).max()
        diff = abs(o["root"] - z["root"][0]).max()
        print(d.name, err, diff)
        assert err < 1e-9 and diff < 1.0e-6


if __name__ == "__main__":
    for i in [4, 8, 16, 32, 64]:
        err = arc(i)
        print("arc", i, *err)
    assert max(err) < 0.001
    for m in sorted(Path(sys.argv[1]).glob("*/mesh.npz")):
        restart(m.parent)
