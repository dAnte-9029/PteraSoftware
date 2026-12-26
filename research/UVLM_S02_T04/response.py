"""Read the shared prefix and either continuation. Based on T03 history."""

import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from diagnostics import series
from model import log
from history import stack, read as baseline, summary
from fluid import S, check
from incidence import root, frame, setup
import audit
import metrics
from local import regions, strip, query


def read(cfg, tag, mode, beats):
    name, angle, _ = cfg["cases"][tag]
    folder, _, port, _ = setup(cfg, name, angle)
    c = port.c
    branch = c.branch = c.fork
    n = c.period
    count = beats * n
    m = dict(np.load(folder / "mesh.npz"))

    def checkpoint(i):
        case = "A" if i <= branch else mode
        return root / (tag + case) / f"{i}.npz"

    def fluid(first, last, keys):
        return stack(map(checkpoint, range(first, last + 1)), keys)

    keys = "x r vel angle root energy U loss acc beta rate q slide film".split()

    def structure(seg):
        names = dict(x="Xt", vel="V", r="rotation", angle="phi")
        with np.load(folder / f"{seg:02}.npz") as z:
            return {k: z[names.get(k, k)] for k in keys}

    seg = branch // n
    prev = structure(seg)
    orig = {k: v[-2:] for k, v in prev.items()}
    first = branch - c.first
    if mode == "A":
        assert beats == 2
        parts = [orig, structure(seg + 1), structure(seg + 2)]
        o = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        o.update(fluid(branch - 1, branch + count, ["F", "gamma"]))
        z = None
    else:
        z = fluid(
            branch + 1,
            branch + count,
            keys
            + " F gamma load points couplePower historyPower power nativePower residual".split(),
        )
        orig.update(fluid(branch - 1, branch, ["F", "gamma"]))
        o = {k: np.concatenate([v, z[k]]) for k, v in orig.items()}
    native = fluid(branch, branch + count, ["nativePower"])["nativePower"]
    D = series(c, m, port, o, z, cfg["main"][name])
    D["nativePower"] = native
    D["step"] = np.arange(branch, branch + count + 1)
    check(D["q"] - (D["step"] * c.dt * c.frequency - 1) * 2 * np.pi)
    if z is not None:
        check(D["power"][1:] - z["power"], 1e-8)
    R = Rotation.from_euler("y", o["beta"][1:, None]).as_matrix()
    local = o["x"][1:] @ R - m["x"]
    D["surface"] = port.H @ local
    D["tip"] -= float(port.H[c.ns] @ m["x"][:, 2])
    rot = R.transpose(0, 2, 1)[:, None] @ o["r"][1:] @ m["r"].transpose(0, 2, 1)
    u = np.concatenate([local, log(rot.reshape(-1, 3, 3)).reshape(local.shape)], 2)
    free = m["free"]
    coord = u[:, free] @ (m["M"][free, None] * m["modes"])
    main = cfg["main"][name]
    D["bend"], D["torsion"] = coord[:, main - 1], coord[:, main]
    D["modalSpeed"] = D[f"v{main}"]
    D["zeroWork"] = D["Pzero"]
    if main > 1:
        D["local"] = D[f"local{main-1}"]
        D["localSpeed"] = D[f"v{main-1}"]
        D["localWork"] = D[f"P{main-1}"]
    D["slack"] = (o["film"][1:, :, 2] <= 0) @ m["area"] / m["area"].sum()
    D["wrinkled"] = (o["film"][1:, :, 1] <= 0) @ m["area"] / m["area"].sum()
    D["rate"] = o["rate"][1:]
    D["power"] = -D["power"]
    D["nativePower"] = -D["nativePower"]
    return S(
        c=c,
        m=m,
        port=port,
        o=o,
        D=D,
        z=z,
        fluid=fluid,
        checkpoint=checkpoint,
        folder=root / (tag + mode + "data"),
    )


def loads(h, angle):
    D, c = h.D, h.c
    rot = frame(angle)
    f = h.o["F"][1:]
    g = f.sum((1, 2))
    D["Fx"], D["Fy"], _ = g.T
    check(g[:, 0] + D["thrust"])
    D["T"], D["L"] = -g @ rot[0], g @ rot[2]
    D["rootPair"] = 2 * D["rootPower"]
    D["lossPair"] = 2 * D["loss"] / c.dt
    check(D["T"] ** 2 + D["L"] ** 2 - D["thrust"] ** 2 - D["Fz"] ** 2, 1e-8)
    torque = np.zeros_like(g)
    for j, (a, b, wind) in enumerate(h.port.maps):
        u = h.o["x"]
        p = (
            (a @ u[1:] + b @ u[:-1]) @ h.port.T[j]
            + h.port.origin[j]
            + wind * c.dt * c.flow
        )
        torque += np.cross(p, np.split(f, 2, axis=1)[j].reshape(p.shape)).sum(1)
    D["Mx"], my, D["Mz"] = torque.T
    check(my - D["My"])
    phase = np.round(np.degrees(D["q"][1:]), 9) % 360
    group = regions(phase, D["rate"][1:], abs(D["rate"]).max())
    out = dict(phase=phase, region=group)
    for key, axis in [("T", -rot[0]), ("L", rot[2])]:
        out[key] = strip(f[1:] @ axis, c)
        check(out[key].sum((1, 2)) - D[key][1:], 1e-9)
    np.savez(h.folder / "loads.npz", **out)


def diagnostics(h, beats, mode):
    D, c = h.D, h.c
    metrics.means.update(["T", "L", "My"])
    metrics.floors.update(T=0.1, L=0.1)
    summary(h, beats, mode)
    if mode == "C":
        v = np.stack(
            [D[f"v{j+1}"] for j in np.flatnonzero(abs(h.m["hz"]) < 0.01)], axis=1
        )
        s = D["surface"].reshape(len(v), c.nc + 1, c.ns + 1, 3)
        metrics.floors.update(outer=0.001, zeroVector=0.001)
        metrics.repeat(
            dict(D, outer=s[:, :, c.ns // 2 :], zeroVector=v), c.period, h.folder
        )
        del metrics.floors["outer"], metrics.floors["zeroVector"]


def stations(h, beats, edges=None):
    c = h.c
    saved = edges or h.fluid(c.first, c.branch + beats * c.period, ["edge", "release"])
    rb = np.zeros((2 * c.ns * c.nc, 4))
    rb.reshape(2, c.nc, c.ns, 4)[:, -1, :, 3] = 0.03 * c.chord
    idx = np.arange(c.ns * c.nc)
    with np.load(h.folder / "loads.npz") as z:
        group = z["region"]
    for b in range(1, beats + 1):
        path = h.folder / f"stations{b}.csv"
        rows = []
        for i in range((b - 1) * c.period + 1, b * c.period + 1):
            # Dense mid-chord time history and periodic full chord screens.
            ids = idx if i % 10 == 0 else idx[idx // c.ns == c.nc // 2 - 1]
            row = query(h, i, saved["edge"], saved["release"], ids, rb)
            row.update(
                region=group[i - 1],
                column=ids % c.ns + 1,
                chord=ids // c.ns + 1,
                low=np.hypot(row["uc"], row["un"]) < 1.0,
            )
            force = h.o["F"][i + 1, ids].sum(1)
            row["weight"] = np.linalg.norm(force, axis=1)
            rows.append(pd.DataFrame(row))
        pd.concat(rows).to_csv(path, index=False)
        print(path, flush=True)


def process(cfg, tag, mode, beats, action):
    zero = tag in cfg["main"]
    if zero:
        import history
        from unittest.mock import patch

        with patch.object(history, "root", Path(cfg["zero"])):
            h = baseline(cfg, tag, False, mode, beats)
            if action in ("all", "stations"):
                edges = h.fluid(
                    h.c.first, h.c.branch + beats * h.c.period, ["edge", "release"]
                )
        ref = pd.read_csv(h.folder / "series.csv")
        for k in ("thrust", "Fz", "My", "power", "rootPower"):
            check(h.D[k] - ref[k].to_numpy(), 1e-8)
        h.folder = root / (tag + mode + "data")
        angle = 0.0
    else:
        h = read(cfg, tag, mode, beats)
        angle = cfg["cases"][tag][1]
    h.folder.mkdir(exist_ok=True)
    if action in ("all", "tables"):
        loads(h, angle)
        diagnostics(h, beats, mode)
        if not zero:
            start = h.c.first if mode == "A" else h.c.branch + 1
            audit.monitor(
                h.folder,
                map(h.checkpoint, range(start, h.c.branch + beats * h.c.period + 1)),
            )
            audit.geometry(h)
            audit.audit(h)
    if action in ("all", "stations"):
        stations(h, beats, edges if zero else None)


if __name__ == "__main__":
    conf, action, workers, *labels = sys.argv[1:]
    cfg = json.load(open(conf))
    assert action in ("all", "tables", "stations")
    with ProcessPoolExecutor(int(workers)) as pool:
        jobs = [
            pool.submit(process, cfg, s[:-2], s[-2], int(s[-1]), action) for s in labels
        ]
        for job in jobs:
            job.result()
