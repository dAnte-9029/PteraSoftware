"""Cold-start independent longitudinal inflows using the T03 integrator."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from chain import root, march, settings, prefix, save
from fine import Wing, S, check, Port, bodies, source, clock, replay_step, invalid, commit
from tiles import install


def frame(degrees):
    a = np.deg2rad(degrees)
    x, z = np.cos(a), np.sin(a)
    return np.array([[x, 0, z], [0, 1, 0], [-z, 0, x]])


def setup(cfg, name, angle):
    data = Path(cfg["source"])
    folder = data / (name + cfg["suffix"])
    c = S(**json.loads((Path(cfg["archive"]) / "config.json").read_text()))
    c.dt = c.reference["dt"]
    c.chord = c.reference["chord"]
    c.seed = False
    c.first = c.start[0]
    c.fork = cfg["branch"]
    assert c.fork - c.first == cfg["end"] - c.fork == 2 * c.period
    m = dict(np.load(folder / "mesh.npz"))
    w = Wing(json.loads(str(m["c"])), float(m["h"]) / 1000, True, False)
    for key in ["X", "e", "tr", "M", "free", "props", "roots"]:
        check(getattr(w, key) - m[key].astype(float))
    check([c.dt - m["dt"], c.frequency - m["f"], c.period - m["N"]])
    with np.load(data / (name + ".npz")) as z:
        assert z["source"] == m["key"] and m["c"] == z["c"]
        check(z["CG"])
        check(z["flowG"] - c.flow)
        check(c.flow[1:])
        c.flow = c.flow[0] * frame(angle)[0]
        port = Port(c, z)
    return folder, w, port, bodies(data / cfg["body"], cfg["mount"], w.c["root"])


def run(cfg, tag, mode, beats, cores):
    name, angle, _ = cfg["cases"][tag]
    os.sched_setaffinity(0, cores)
    os.environ["WAKE_THREADS"] = str(len(cores))
    install()
    folder, w, port, body = setup(cfg, name, angle)
    c = port.c
    out = root / (tag + "A")
    files = [__file__, root / "tiled.so"]
    if mode == "pre":
        settings(cfg, out, name, files)
    else:
        assert (out / f"{c.fork}.npz").is_file()
        settings(cfg, out, name, files)
    h = S(release=np.empty((0, 2, c.ns)), grid=np.empty((2, 0, c.ns + 1, 3)))
    last = cfg["end"] if mode == "A" else c.fork
    if mode != "C":
        prefix(out, c.first, cfg["end"])
    for i, o in source(folder, w, c, c.first, last):
        check(np.array(clock(i, c, w)) - [o[k] for k in ("q", "beta", "rate")])
        p = out / f"{i}.npz"
        if p.exists():
            with np.load(p) as data:
                z = dict(data)
            check(z["x"] - w.x)
            check(z["vel"] - w.vel)
            check(z["surface"] - port.surface(w.x))
            check(z["ageMax"] - (i - c.first) * c.dt)
            check(z["shift"] - c.dt * c.flow)
            assert z["step"] == i and not invalid(z)
        else:
            assert mode == "pre" or mode == "A" and i > c.fork
            z = replay_step(i, w, port, body, h, o)
            if invalid(z):
                save(out / f"rejected{i}.npz", z)
                raise ArithmeticError(("geometry", i))
            save(p, z)
            if i % 50 == 0 or i <= c.first + 3 or i == last:
                print(tag, i, z["stamp"], z["wall"], z["normalRel"], flush=True)
        if i == c.first + 1:
            h.grid = z["edge"][:, None]
        h = commit(h, z)
    if mode == "C":
        dest = root / (tag + "C")
        settings(cfg, dest, name, files + [out / "run.json"])
        march(w, port, body, h, c.fork, c.fork + beats * c.period, dest)


if __name__ == "__main__":
    path, mode, count, *tags = sys.argv[1:]
    cfg = json.loads(Path(path).read_text())
    assert mode in ("pre", "A", "C") and 2 <= int(count) <= 6
    assert tags and len(set(tags)) == len(tags)
    with ProcessPoolExecutor(len(tags)) as pool:
        jobs = [pool.submit(run, cfg, t, mode, int(count), cfg["cases"][t][2]) for t in tags]
        for job in jobs:
            job.result()
