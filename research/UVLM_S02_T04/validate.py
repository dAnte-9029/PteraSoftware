"""Verify published states without advancing any time step."""

import sys
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from chain import digest, verify, prefix, restore
from fluid import check, peak, norm
from incidence import setup, root, source, S, commit


def inspect_state(z, i, c):
    assert int(z["step"]) == i
    check(z["shift"] - c.flow * c.dt)
    check(z["ageMax"] - (i - c.first) * c.dt)
    g = z["gamma"].reshape(2, c.nc, c.ns)
    check(g[:, -1] - z["release"], 0)
    f = z["F"].reshape(2, c.nc, c.ns, 5, 3)
    scale = norm(f).sum()
    sym = peak(f[0] - f[1, :, ::-1][:, :, [2, 1, 0, 3, 4]] * [1, -1, 1]) / max(
        scale, 1e-30
    )
    mirror = peak(g[0] - g[1, :, ::-1]) / max(peak(g), 1e-30)
    check([sym, mirror], 1e-7)
    return dict(step=i, mirrorForce=sym, mirrorGamma=mirror)


def replay(cfg, tag, beats):
    name, angle, _ = cfg["cases"][tag]
    folder, w, p, _ = setup(cfg, name, angle)
    c = p.c
    a = root / (tag + "A")
    b = root / (tag + "C")
    end = c.fork + beats * c.period
    prefix(a, c.first, cfg["end"])
    prefix(b, c.fork + 1, end)
    for d in [a, b]:
        run = json.loads((d / "run.json").read_text())
        assert run["case"] == name and run["config"] == cfg
        assert all(digest(k) == v for k, v in run["hashes"].items())
    h = S(release=np.empty((0, 2, c.ns)), grid=np.empty((2, 0, c.ns + 1, 3)))
    rows = []
    lines = []
    for i, _ in source(folder, w, c, c.first, c.fork):
        with np.load(a / f"{i}.npz") as buf:
            z = dict(buf)
        check(z["x"] - w.x)
        check(z["vel"] - w.vel)
        check(z["surface"] - p.surface(w.x))
        rows.append(dict(mode="pre", **inspect_state(z, i, c)))
        if i == c.first + 1:
            h.grid = z["edge"][:, None]
        lines.append(z["edge"])
        h = commit(h, z)
    for mode, path, last in [("A", a, cfg["end"]), ("C", b, end)]:
        state = h
        edges = lines.copy()
        for i in range(c.fork + 1, last + 1):
            with np.load(path / f"{i}.npz") as buf:
                z = dict(buf)
            if mode == "C":
                verify(w, state, p, z, i)
                state = restore(w, state, z)
            else:
                state = commit(state, z)
            edges.append(z["edge"])
            row = inspect_state(z, i, c)
            if i % c.period == 0:
                order = np.arange(len(edges) - 1, -1, -1)
                expected = np.stack(edges, axis=1)[:, order.clip(1)]
                expected += order[::-1][None, :, None, None] * c.dt * c.flow
                row["gridError"] = peak(expected - state.grid)
                check(row["gridError"])
            rows.append(dict(mode=mode, **row))
    pd.DataFrame(rows).to_csv(root / (tag + "-restore.csv"), index=False)


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        jobs = [pool.submit(replay, cfg, t[:-1], int(t[-1])) for t in sys.argv[3:]]
        for job in jobs:
            job.result()
