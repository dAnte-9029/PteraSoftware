"""Recompute geometry, time layers, structural balance and load identities."""

import numpy as np
import pandas as pd
from interface import panels
from geometry import unit, adjacent, dot
from model import Wing, log, ry
from fluid import check, norm, peak, lattice

from screening import invalid


def monitor(folder, files):
    rows = []
    for path in files:
        with np.load(path) as z:
            d = {
                k: z[k].item()
                for k in z.files
                if k
                not in {
                    "beam",
                    "film",
                    "F",
                    "gamma",
                    "edge",
                    "release",
                    "points",
                    "surface",
                    "corners",
                    "load",
                    "x",
                    "acc",
                    "vel",
                    "r",
                    "delta",
                    "prev",
                    "trace",
                    "root",
                    "shift",
                }
            }
            assert d["step"] == int(path.stem) and not invalid(d)
            for key, tol in [
                ("residual", 1e-7),
                ("normalRel", 1e-8),
                ("mirror", 1e-7),
                ("workError", 1e-9),
                ("wrench", 1e-9),
            ]:
                if key in d:
                    check(d[key], tol)
            if "trace" in z:
                trace = z["trace"]
                assert trace[-1, 1] == 1 and trace[-1, 0] == d["residual"]
            rows.append(d)
    table = pd.DataFrame(rows)
    check(np.diff(table.step) - 1, 0)
    table.to_csv(folder / "checks.csv", index=False)


def geometry(h):
    m, o, port, c = h.m, h.o, h.port, h.c
    conf = json_load(m)
    raw = panels(conf, dict(x=m["X"], tr=m["tr"]), c.ns, c.nc)[0].toarray()
    changed = abs(raw - port.H).max(1) > 1e-9
    affected = changed[port.faces].any(axis=1)
    tr = m["tr"]
    a, b = adjacent(tr)
    center = m["X"][tr].mean(1)
    patch = (center[:, 0] < conf["ribs"][0][0]) & (center[:, 1] > conf["rear"])
    far = ~(patch[a] | patch[b])
    ref = (port.H @ m["X"])[port.faces]

    def corners(x):
        edges = np.roll(x, -1, axis=1) - x
        return np.cross(edges, np.roll(edges, -1, axis=1))

    normal = norm(corners(ref).mean(1))
    rows = []
    for j, x in enumerate(o["x"][2:], 2):
        y = x[tr]
        n = unit(np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]))
        cos = dot(n[a], n[b])
        slack = o["film"][j, :, 2] <= 0
        outside = slack & ~patch
        row = dict(
            step=c.branch + j - 1,
            fold=(cos <= 0).sum(),
            minFar=cos[far].min(),
            foldFar=(cos[far] <= 0).sum(),
            slackPatch=(slack & patch).sum(),
            slackFar=outside.sum(),
            slackIDs=" ".join(map(str, np.flatnonzero(slack))),
            correction=norm((raw - port.H) @ x).max(),
        )
        for tag, frame in [("ref", x), ("mid", (x + o["x"][j - 1]) / 2)]:
            q = corners((port.H @ frame)[port.faces])
            jac = dot(q, unit(q.mean(1))[:, None]).min(1) / normal
            row[tag + "Patch"] = jac[affected].min()
            row[tag + "Far"] = jac[~affected].min()
            check((jac <= 1e-8).astype(float), 0)
        rows.append(row)
    pd.DataFrame(rows).to_csv(h.folder / "regions.csv", index=False)


def json_load(m):
    import json

    return json.loads(str(m["c"]))


def audit(h):
    m, o, z, c, p = h.m, h.o, h.z, h.c, h.port
    w = Wing(json_load(m), float(m["h"]) / 1000, True, False)
    dt = c.dt

    def delta(j):
        return np.c_[
            o["x"][j] - o["x"][j - 1], log(o["r"][j] @ o["r"][j - 1].transpose(0, 2, 1))
        ]

    inc = delta(1)
    rows = []
    for j in range(2, len(o["x"])):
        i = c.branch + j - 1
        x, r, v = o["x"][j], o["r"][j], o["vel"][j]
        w.x, w.r = o["x"][j - 1], o["r"][j - 1]
        last = o["vel"][j - 1]
        d = delta(j)
        check((1.5 * d - 0.5 * inc) / dt - v)
        inc = d
        check(x[w.roots[0]])
        check(r[w.roots[0]] - ry(o["beta"][j]))
        check(x[w.roots[1], [0, 2]])
        check(r[w.roots[1]] - ry(o["angle"][j]))
        check(r @ r.transpose(0, 2, 1) - np.eye(3))
        acc = (1.5 * v - 2 * last + 0.5 * o["vel"][j - 2]) / dt
        check(acc - o["acc"][j], 1e-8)
        g, _, info = w.system(x, r, dt)
        res = g + w.M * acc
        if z is not None:
            res[:, :3] -= z["load"][j - 2]
        check(res[w.free], 1e-7 if z is not None else 2e-7)
        check(res[w.roots] - o["root"][j])
        for key in ["U", "loss", "film"]:
            check(info[key] - o[key][j])
        s = lattice(p.surface(x), p.surface(w.x), c)
        force = o["F"][j]
        points = s.points.transpose(1, 0, 2)
        if z is not None:
            check(s.points - z["points"][j - 2])
        df = o["gamma"][j] - o["gamma"][j - 1]
        unsteady = peak(force[:, 4] + (c.rho * df * s.area / dt)[:, None] * s.normal)
        check(unsteady)
        scale = norm(force).sum()
        arm = norm(points).max()
        n = c.nc * c.ns
        reflected = force[n:].reshape(c.nc, c.ns, 5, 3)[:, ::-1][:, :, [2, 1, 0, 3, 4]]
        sym = peak(force[:n] - reflected.reshape(n, 5, 3) * [1, -1, 1]) / scale
        check(sym, 1e-7)
        err = 0
        for side, (a, b, wind) in enumerate(p.maps):
            sl = slice(side * n, (side + 1) * n)
            f = force[sl].reshape(-1, 3)
            A = a.T @ f
            B = b.T @ f
            X = x @ p.T[side] + p.origin[side]
            Y = w.x @ p.T[side] + p.origin[side]
            torque = np.cross(points[sl], force[sl]).sum((0, 1))
            moment = (
                np.cross(X, A).sum(0)
                + np.cross(Y, B).sum(0)
                + np.cross(dt * c.flow, (wind.T @ f)[0])
            )
            err = max(
                err,
                peak(moment - torque) / (scale * arm),
                peak((A + B).sum(0) - f.sum(0)) / scale,
            )
            if side == 0 and z is not None:
                applied = z["load"][j - 2] @ p.T[0]
                err = max(
                    err,
                    peak(np.cross(X, applied).sum(0) - torque) / (scale * arm),
                    peak(applied.sum(0) - f.sum(0)) / scale,
                )
        check(err, 1e-9)
        rows.append(
            dict(
                step=i,
                sym=sym,
                transfer=err,
                residual=peak(res[w.free]),
                unsteady=unsteady,
            )
        )
    pd.DataFrame(rows).to_csv(h.folder / "audit.csv", index=False)
