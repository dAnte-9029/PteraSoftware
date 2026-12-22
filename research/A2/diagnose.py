import sys, json
from pathlib import Path
import numpy as np
import model  # noqa: F401 - make A1 numerical helpers available
import frame2
from analysis import norm, harm
from concurrent.futures import ProcessPoolExecutor
import csv


def stress(m, z):
    c = json.loads(str(m["c"]))
    e = m["e"]
    radius = np.array([c["section"][min(2, j)][0] * 0.5 for j in m["group"]])
    EI = m["props"][:, 2]
    M = []
    for x, r in zip(z["Xt"], z["rotation"]):
        R = r.reshape(-1, 3)
        g, H, _ = frame2.beam(x, R, x, R, e, m["props"], 0.0)
        M.append(g.reshape(-1, 2, 6)[:, :, 3:])
    M = np.array(M)
    t = (z["rotation"][:, e] @ m["props"][:, None, 4:, None])[..., 0]
    moment = norm(np.cross(t, M)).max(2)
    eps = abs(z["beam"][:, :, 2]) + moment * radius / EI
    return eps * c["E"] / 1e6


def audit(d):
    with np.load(d / "mesh.npz") as z:
        m = dict(z)
    obs = []
    last = None
    idx = m["X"][:, 0].argmax()
    for p in sorted(d.glob("[0-9][0-9].npz")):
        with np.load(p) as z:
            a, b = m["roots"]
            x = z["Xt"]
            B = z["rotation"][:, a]
            u = x @ B - m["X"]
            tip = u[:, idx]
            r = z["root"]
            sl = z["slide"]
            phi = z["phi"]
            delta = z["beta"] - phi
            film = z["film"]
            s = stress(m, z) if int(p.stem) in [10, 22] else None
            J = np.sqrt(
                np.maximum(
                    0,
                    np.prod(
                        1
                        + 2
                        * (
                            film[:, :, 3:]
                            - json.loads(str(m["c"]))["T"]
                            / json.loads(str(m["c"]))["C"]
                        ),
                        axis=-1,
                    ),
                )
            )
            tau = r[:, 0, 4]
            k, l = np.unravel_index(J.argmin(), J.shape)
            row = dict(
                cycle=int(p.stem),
                peak=norm(tip).max() * 1000,
                cycleRMS=(
                    np.nan
                    if last is None
                    else np.sqrt(np.mean(norm(tip - last) ** 2)) * 1000
                ),
                slide=1000 * abs(sl).max(),
                angle=np.rad2deg(abs(delta).max()),
                torque=abs(tau).max(),
                stress=0 if s is None else s.max(),
                tension=film[:, :, 2].max(),
                jac=J.min(),
                jac01=np.percentile(J, 1),
                min_id=int(l),
                joint=abs(x[:, b, [0, 2]]).max(),
                free_force=abs(r[:, 1, [1, 4]]).max(),
                power=z["power"].mean() if "power" in z else (tau * z["rate"]).mean(),
                H3=harm(tip[:, 2])[2] * 1000,
                H1=harm(tip[:, 2])[0] * 1000,
            )
            obs.append(row)
            last = tip
    with (d / "cycles.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=obs[0])
        w.writeheader()
        w.writerows(obs)
    print(
        d.name,
        len(obs),
        *[
            round(obs[-1][k], 4)
            for k in (
                "peak",
                "cycleRMS",
                "slide",
                "angle",
                "torque",
                "stress",
                "tension",
                "jac",
                "power",
                "H3",
            )
        ],
        min(row["jac"] for row in obs),
        flush=True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(audit, sorted(Path(sys.argv[1]).glob("W[45]_[456]_55_360_10"))))
