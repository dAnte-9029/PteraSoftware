"""Read-only reductions of a matched history fork. All outputs stay local."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import audit
from diagnostics import series
from fluid import S, check, peak, lattice, norm, aero
from history import stack, summary
from incidence import frame, root
from local import query
from memory import base, Schedule
from model import log, Wing
from replay import wake
from scipy.spatial.transform import Rotation


def translate(x, aft, up, rear):
    """Symmetric root pair acting on the fuselage. Input root forces act on one wing."""
    return x.assign(
        MP=x.My + aft * x.Fz + up * x.thrust,
        RX=-2 * (x.root0_1 + x.root1_1),
        RZ=2 * (x.root0_2 + x.root1_2),
        RM=-2 * (x.root0_3 + x.root1_3 + (rear + x.slide) * x.root1_2),
    )


def constrained(h, required):
    """Audit inverse constraint demand on prescribed frames, including internal work."""
    c, m, o, D = h.c, h.m, h.o, h.D
    w = Wing(audit.json_load(m), float(m["h"]) / 1000, True, False)
    rows = []
    for j in range(2, len(o["x"])):
        x, r, v, acc = (o[k][j] for k in ("x", "r", "vel", "acc"))
        w.x, w.r = o["x"][j - 1], o["r"][j - 1]
        g, _, info = w.system(x, r, c.dt)
        f = required[j - 2]
        check(g + w.M * acc - f)
        for key in ("U", "loss", "film"):
            check(info[key] - o[key][j])
        s = lattice(h.port.surface(x), h.port.surface(w.x), c)
        df = o["gamma"][j] - o["gamma"][j - 1]
        check(o["F"][j, :, 4] + (c.rho * df * s.area / c.dt)[:, None] * s.normal)

        def torque(a):
            return (np.cross(x, a[:, :3]) + a[:, 3:]).sum(0)

        for k, value in [("f", f[:, :3].sum(0)), ("m", torque(f))]:
            for axis, val in enumerate(value):
                D[k + str(axis)][j - 1] = val
        D["lin"][j - 1] = norm(g[:, :3].sum(0))
        D["ang"][j - 1] = norm(torque(g))
        total = (v * f).sum()
        # Use the stored applied wrench work, distinct from the point diagnostic.
        air = h.applied[j - 2]
        D["received"][j - 1] = air
        D["rootPower"][j - 1] = total - air
        rows.append(
            dict(
                step=c.branch + j - 1,
                required=total,
                applied=air,
                constraint=total - air,
            )
        )
    pd.DataFrame(rows).to_csv(h.folder / "constraints.csv", index=False)


def read(job, kind, beats):
    cfg = json.loads(Path(job["config"]).read_text())
    b = base(cfg, job)
    c = b.c
    c.branch = b.start
    count = job["duration"] * c.period
    end = b.start + count + beats * c.period
    name, angle, _ = cfg["cases"][job["tag"]]
    main = cfg["main"][name]
    d = root / (kind + "data")
    d.mkdir(exist_ok=True)

    def file(i):
        if i <= b.start or (kind == "hold" and i <= b.start + count):
            return b.ref(i)
        return root / kind / f"{i}.npz"

    def get(first, last, keys):
        return stack(map(file, range(first, last + 1)), keys.split())

    keys = "x r vel angle energy U loss acc beta rate q slide film F gamma nativePower"
    o = get(b.start - 1, end, keys)
    m = dict(np.load(b.folder / "mesh.npz"))
    if kind == "replay":
        o["root"] = np.zeros((len(o["x"]), 2, 6))
        z = None
    else:
        o.update(get(b.start - 1, end, "root"))
        z = get(b.start + 1, end, "load points couplePower historyPower power")
    D = series(c, m, b.port, o, z, main)
    D.update(
        step=np.arange(b.start, end + 1),
        rate=o["rate"][1:],
        nativePower=-o["nativePower"][1:],
    )
    D["power"] *= -1
    check(D["power"][1:] + get(b.start + 1, end, "power")["power"], 1e-8)
    R = Rotation.from_euler("y", o["beta"][1:, None]).as_matrix()
    dx = o["x"][1:] @ R - m["x"]
    D["tip"] -= float(b.port.H[c.ns] @ m["x"][:, 2])
    rot = R.transpose(0, 2, 1)[:, None] @ o["r"][1:] @ m["r"].transpose(0, 2, 1)
    u = np.concatenate([dx, log(rot.reshape(-1, 3, 3)).reshape(dx.shape)], 2)
    free = m["free"]
    modes = u[:, free] @ (m["M"][free, None] * m["modes"])
    D["bend"], D["torsion"] = modes[:, main - 1], modes[:, main]
    D["bendRate"], D["torsionRate"] = D[f"v{main}"], D[f"v{main+1}"]
    forces = o["F"][1:].sum((1, 2))
    D["T"], D["L"] = -forces @ frame(angle)[0], forces @ frame(angle)[2]
    D["L5"] = o["F"][1:, :, 4].sum(1) @ frame(angle)[2]
    h = S(c=c, m=m, o=o, z=z, D=D, port=b.port, folder=d)
    audit.geometry(h)
    if z is None:
        zc = get(b.start + 1, end, "required material")
        h.applied = zc["material"]
        constrained(h, zc["required"])
    else:
        audit.audit(h)
    summary(h, job["duration"] + beats, "diagnostic")
    x = translate(pd.DataFrame(D), *job["point"], b.w.c["rear"])
    if kind == "replay":
        x = x.drop(columns=["front", "RX", "RZ", "RM", "rootPower"])
    else:
        x["rootPair"] = 2 * x.rootPower
    clock = Schedule(
        b.start, count, job["margin"], 0 if kind == "hold" else job["amplitude"]
    )
    steps = x.step.to_numpy()
    commands = pd.DataFrame([clock.sample(i, c, b.w) for i in steps])
    for k in ("q", "beta", "rate"):
        check(x[k].values - commands[k].values)
    for k in ("hz", "hzRate", "driveAcc", "warp"):
        x[k] = commands[k]
    a = m["roots"][0]
    x["boundaryRate"] = o["vel"][1:, a, 4]
    x["boundaryAcc"] = o["acc"][1:, a, 4]
    x["elapsed"] = (steps - b.start) * c.dt
    x["phase"] = np.rad2deg(x.q) % 360
    x["lossPair"] = 2 * x.loss / c.dt
    x["gammaRms"] = np.sqrt(np.mean(o["gamma"][1:] ** 2, axis=1))
    x.to_csv(d / "motion.csv", index=False)
    edges = get(c.first, end, "release edge")
    np.savez(
        d / "fields.npz",
        gammaField=o["gamma"][1:],
        edge=edges["edge"][b.start - c.first :],
        surface=b.port.H @ o["x"][1:],
        velocity=b.port.H @ o["vel"][1:, :, :3],
    )
    return h, edges


def sample(h, edges, first, last, near_rows, column):
    """Age-limited induction and the full wake evaluated at the same material points."""
    c = h.c
    n = c.ns * c.nc
    rb = np.zeros((2 * n, 4))
    rb.reshape(2, c.nc, c.ns, 4)[:, -1, :, 3] = 0.03 * c.chord
    j = (c.nc // 2 - 1) * c.ns + column - 1
    rows = []
    for i in range(first, last + 1):
        r = query(h, i, edges["edge"], edges["release"], np.arange(n), rb)
        k = c.branch - c.first + i
        m = min(near_rows, k - 1)
        age = np.arange(m + 1)
        grid = (
            edges["edge"][k - age].transpose(1, 0, 2, 3)
            + age[None, :, None, None] * c.dt * c.flow
        )
        pts, g, radius, t = wake(grid, edges["release"][k - m : k], m, c)
        p = np.array([[r["point" + s][j] for s in "xyz"]])
        counters = np.zeros(3, dtype=np.int64)
        v = aero.collapsed_velocities_from_ring_vortices(
            p, *pts, g, radius, counters, t, c.nu
        )
        check(counters, 0)
        force = norm(h.o["F"][i + 1, :n].sum(1))
        alpha = abs(r["alpha"])
        rows.append(
            dict(
                step=c.branch + i,
                nearZ=v[0, 2],
                oldZ=r["wakez"][j] - v[0, 2],
                **{a: r[a][j] for a in "theta relz alpha gamma dgamma wakez".split()},
                normal=peak(r["normalError"]),
                alphaMax=alpha.max(),
                ucMin=r["uc"].min(),
                speedMin=np.hypot(r["uc"], r["un"]).min(),
                weight=force.sum(),
                high30=force[alpha >= 30].sum(),
                high45=force[alpha >= 45].sum(),
                count30=(alpha >= 30).sum(),
                count45=(alpha >= 45).sum(),
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path, kind, beats = sys.argv[1:]
    job = json.loads(Path(path).read_text())
    h, e = read(job, kind, int(beats))
    for j in range(job["duration"] + int(beats)):
        a = sample(
            h, e, j * h.c.period + 1, (j + 1) * h.c.period, job["near"], job["column"]
        )
        a.to_csv(h.folder / f"flow{j+1}.csv", index=False)
        print(kind, j + 1, flush=True)
