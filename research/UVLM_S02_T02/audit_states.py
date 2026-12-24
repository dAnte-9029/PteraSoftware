"""Rebuild BDF and reference-surface diagnostics from accepted states only."""

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from interface import panels
from fluid import peak, norm, check
from march import init, commit, clock
from model import log, ry


def audit(cfg, name, feed, out):
    w, port, _, h = init(cfg, name, cfg["branch"])
    c = port.c
    raw = panels(w.c, dict(x=w.X, tr=w.tr), c.ns, c.nc)[0].toarray()
    patch = np.abs(raw - port.H).max(1) > 1e-9
    face = patch[port.faces].any(1)
    A = port.H @ w.X
    ref = np.cross(
        A[port.faces[:, 1]] - A[port.faces[:, 3]],
        A[port.faces[:, 2]] - A[port.faces[:, 0]],
    )
    dt = c.dt
    rows = []
    components = []
    base = h.grid.copy()
    for i in range(cfg["branch"] + 1, cfg["end"] + 1):
        with np.load(feed / f"{i}.npz") as data:
            z = dict(data)
        x, r, v = z["x"], z["r"], z["vel"]
        q, beta, rate = clock(i, c, w)
        delta = np.c_[x - w.x, log(r @ w.r.transpose(0, 2, 1))]
        acc = (1.5 * v - 2 * w.vel + 0.5 * w.prev) / dt
        check((1.5 * delta - 0.5 * w.delta) / dt - v)
        check(z["delta"] - delta)
        check(acc - z["acc"])
        check(z["prev"] - w.vel)
        check(x[w.roots[0]])
        check(r[w.roots[0]] - ry(beta))
        check(x[w.roots[1], [0, 2]])
        check(r[w.roots[1]] - ry(z["angle"]))
        g, _, o = w.system(x, r, dt)
        res = g + w.M * acc
        res[:, :3] -= z["load"]
        check(res[w.free], 1e-7)
        check(res[w.roots] - z["root"])
        check([o["U"] - z["U"], o["loss"] - z["loss"]])
        check(r @ r.transpose(0, 2, 1) - np.eye(3))
        check(np.linalg.det(r) - 1)
        grid = port.H @ x
        patchMove = norm((raw - port.H) @ x)
        s = grid[port.faces]
        e = np.roll(s, -1, 1) - s
        wp = np.cross(e, np.roll(e, -1, 1))
        cen = wp.mean(1)
        jac = (wp * cen[:, None]).sum(2).min(1) / norm(cen) * 2 / norm(ref)
        check(jac.min() - z["refjac"])
        cp = z["surface"][:, port.faces]
        areaVector = (
            np.cross(cp[:, :, 3] - cp[:, :, 1], cp[:, :, 0] - cp[:, :, 2]).reshape(
                -1, 3
            )
            * 0.5
        )
        unsteady = -c.rho * (z["gamma"] - h.gamma)[:, None] * areaVector / dt
        check(z["F"][:, 4] - unsteady)
        check(z["release"] - z["gamma"].reshape(2, c.nc, c.ns)[:, -1], 0)
        check(
            z["edge"]
            - z["surface"][:, -c.ns - 1 :]
            - 0.25
            * (h.surface[:, -c.ns - 1 :] - z["surface"][:, -c.ns - 1 :] + dt * c.flow)
        )
        p = z["points"].transpose(1, 0, 2)
        f = z["F"]
        scale = norm(f).sum()
        mv = (p - h.points.transpose(1, 0, 2)) / dt
        check((z["nativePower"] - (f * mv).sum()) / (scale * norm(mv).max()), 1e-9)
        forces = f.sum(0)
        moments = np.cross(p, f).sum(0)
        layerError = 0.0
        pointPower = np.zeros(5)
        for j, (a, b, wind) in enumerate(port.maps):
            sl = slice(j * c.ns * c.nc, (j + 1) * c.ns * c.nc)
            T = port.T[j]
            u = f[sl].reshape(-1, 3)
            now, old = a.T @ u, b.T @ u
            X, Y = x @ T + port.origin[j], w.x @ T + port.origin[j]
            couple = np.cross(dt * c.flow, (wind.T @ u)[0])
            error = (
                np.cross(X, now).sum(0)
                + np.cross(Y, old).sum(0)
                + couple
                - np.cross(p[sl], f[sl]).sum((0, 1))
            )
            layerError = max(
                layerError,
                peak(error) / (scale * norm(p).max()),
                peak((now + old).sum(0) - u.sum(0)) / scale,
            )
            velocity = (a @ v[:, :3] + b @ w.vel[:, :3]) @ T
            pointPower += (velocity * u).reshape(-1, 5, 3).sum((0, 2))
        check(layerError, 1e-9)
        check((pointPower.sum() - z["power"]) / max(1, abs(z["power"])), 1e-9)
        for j in range(5):
            components.append(
                dict(
                    step=i,
                    term=j,
                    power=pointPower[j],
                    **dict(zip("Fx Fy Fz Mx My Mz".split(), [*forces[j], *moments[j]])),
                )
            )
        load = z["load"] @ port.T[0]
        force = load.sum(0) * [2, 0, 2]
        moment = np.cross(x @ port.T[0] + port.origin[0], load).sum(0) * [0, 2, 0]
        # Side-specific native arithmetic can leave tiny odd components.
        pairError = max(
            peak(force - forces.sum(0)) / scale,
            peak(moment - moments.sum(0)) / (scale * norm(p).max()),
        )
        check(pairError, 1e-7)
        mirrored = f[len(f) // 2 :].reshape(c.nc, c.ns, 5, 3)[:, ::-1][
            :, :, [2, 1, 0, 3, 4]
        ]
        mirrorF = (
            peak(f[: len(f) // 2] - mirrored.reshape(-1, 5, 3) * [1, -1, 1]) / scale
        )
        check(mirrorF, 1e-7)
        dF = peak(forces.sum(0) - f.sum(1).sum(0)) / scale
        dM = peak(moments.sum(0) - np.cross(p, f).sum(1).sum(0)) / (
            scale * norm(p).max()
        )
        check([dF, dM], 1e-9)
        trace = z["trace"]
        assert trace[-1, 1] == 1 and trace[-1, 0] < 1.0e-7
        h = commit(h, z)
        w.restore({k: z[k] for k in w.save()})
        advect = peak(
            h.grid[:, -len(base[0]) :] - base - (i - cfg["branch"]) * dt * c.flow
        )
        check(advect)
        rows.append(
            dict(
                step=i,
                patchJac=jac[face].min(),
                outsideJac=jac[~face].min(),
                patchMove=patchMove.max(),
                mirrorF=mirrorF,
                pairError=pairError,
                forceError=dF,
                momentError=dM,
                layerError=layerError,
                residual=peak(res[w.free]),
                initial=trace[0, 0],
                lastLoadChange=trace[-1, 2],
                advect=advect,
                unsteady=peak(f[:, 4] - unsteady),
            )
        )
    pd.DataFrame(rows).to_csv(out / "audit.csv", index=False)
    pd.DataFrame(components).to_csv(out / "components.csv", index=False)


if __name__ == "__main__":
    conf, name, folder, out = sys.argv[1:]
    audit(json.load(open(conf)), name, Path(folder), Path(out))
