"""Small input diagnostic at matched frequency, same ramp and passive joint."""

from run import Wing, drive, ramp
import numpy as np
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor


def small(d):
    with np.load(d / "mesh.npz") as m:
        w = Wing(json.loads(str(m["c"])), float(m["h"]) / 1000, True)
        dt, f = float(m["dt"]), float(m["f"])
        w.restore({k: m[k] for k in w.save()})
        N = int(m["N"])
    frac = 0.02
    idx = np.argmax(w.X[:, 0])
    file = d / "small.csv"
    if not file.exists():
        rows = []
        for i in range(N * 10):
            q, _ = ramp((i + 1) * dt, f)
            b = frac * drive(w.c, q)[0]
            out = w.step(dt, b)
            rows.append(
                [
                    q,
                    b,
                    *((w.x[idx] @ w.r[w.roots[0]] - w.X[idx]) / frac),
                    out["root"][0, 4] / frac,
                ]
            )
        np.savetxt(
            file.with_suffix(".part"),
            rows,
            delimiter=",",
            header="q,beta,scaled_x,scaled_y,scaled_z,scaled_torque",
        )
        file.with_suffix(".part").replace(file)
    z = np.loadtxt(file, delimiter=",")[-N:]
    print(
        d.name,
        "scaled peaks norm,z,tau",
        np.linalg.norm(z[:, 2:5], axis=1).max(),
        abs(z[:, 4]).max(),
        abs(z[:, 5]).max(),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        list(p.map(small, Path(sys.argv[1]).glob("W4_[456]_55_360_10")))
