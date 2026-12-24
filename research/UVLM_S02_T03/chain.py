"""Continue an immutable accepted chain without a prescribed future."""

from pathlib import Path
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from march import init, restore, attempt, commit, invalid, clock, check, lattice, digest
from model import log, ry

root = Path("private")


def settings(cfg, out, name, files):
    out.mkdir(exist_ok=True)
    key = dict(
        case=name,
        config=cfg,
        hashes={str(f): digest(f) for f in [__file__, root / "inputs.sha256", *files]},
    )
    file = out / "run.json"
    if file.exists():
        assert json.loads(file.read_text()) == key
    else:
        with file.open("x") as stream:
            json.dump(key, stream, indent=2)


def save(p, z):
    tmp = p.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez(f, **z)
    os.link(tmp, p)
    tmp.unlink()


def verify(w, h, port, z, i):
    c = port.c
    assert z["step"] == i and z["trace"][-1, 1] == 1 and z["residual"] <= 1e-7
    q, beta, rate = clock(i, c, w)
    check([z["time"] - i * c.dt, z["beta"] - beta, z["rate"] - rate, z["q"] - q])
    check(z["prev"] - w.vel)
    check(z["r"][w.roots[1]] - ry(z["angle"]))
    inc = np.c_[z["x"] - w.x, log(z["r"] @ w.r.transpose(0, 2, 1))]
    check(inc - z["delta"])
    check((1.5 * inc - 0.5 * w.delta) / c.dt - z["vel"])
    check((1.5 * z["vel"] - 2 * w.vel + 0.5 * w.prev) / c.dt - z["acc"])
    check(z["shift"] - c.dt * c.flow)
    check(z["surface"] - port.surface(z["x"]))
    s = lattice(z["surface"], h.surface, c)
    for key in ["edge", "points", "corners"]:
        check(getattr(s, key) - z[key])
    check(z["release"] - z["gamma"].reshape(2, c.nc, c.ns)[:, -1], 0)
    check(z["ageMax"] - len(h.release) * c.dt)
    assert not invalid(z)


def prefix(out, first, last):
    """Refuse gaps and incomplete publications before computing another step."""
    if any(out.glob("*.tmp")) or any(out.glob("rejected*.npz")):
        raise RuntimeError("inspect incomplete or rejected checkpoint")
    ids = sorted(int(f.stem) for f in out.glob("*.npz"))
    if ids and (ids[-1] > last or ids != list(range(first, ids[-1] + 1))):
        raise RuntimeError("non-contiguous or incompatible history")


def march(w, port, body, h, start, end, out):
    prefix(out, start + 1, end)
    c = port.c
    for i in range(start + 1, end + 1):
        p = out / f"{i}.npz"
        if p.exists():
            with np.load(p) as data:
                z = dict(data)
            verify(w, h, port, z, i)
            h = restore(w, h, z)
            continue
        old = w.save()
        try:
            sample = i == start + 1 or i % c.period in (
                0,
                c.period // 4,
                3 * c.period // 4,
            )
            z = attempt(w, h, port, body, i, True, 1e-7, sample, None)
            if invalid(z):
                save(out / f"rejected{i}.npz", z)
                raise ArithmeticError(("geometry", i))
            nxt = commit(h, z)
            save(p, z)
            h = nxt
        except BaseException:
            w.restore(old)
            raise
        if i % 40 == 0 or sample:
            print(out, i, z["stamp"], z["wall"], z["residual"], z["ageMax"], flush=True)


def coarse(job):
    cfg, name, beats, cpus = job
    if cpus:
        os.sched_setaffinity(0, cpus)
    assert 3 <= beats <= 6
    base = Path(cfg["feed"])
    out = root / (name + "C")
    settings(cfg, out, name, [base / "source.sha256", base / "wake.so"])
    w, port, body, h = init(cfg, name, cfg["branch"])
    c = port.c
    assert cfg["end"] == cfg["branch"] + 2 * c.period
    old = base / (name + "feed")
    files = [
        "private/config.json",
        "private/inputs.sha256",
        "private/wake.so",
        "march.py",
        "coupling.py",
        "fluid.py",
        "screening.py",
    ]
    fp = hashlib.sha256(
        "".join(digest(base.parent / f) for f in files).encode()
    ).hexdigest()
    assert json.load(open(old / "run.json")) == dict(
        fingerprint=fp, mode="C", tol=1e-7, case=name, start=cfg["branch"]
    )
    origin = h.grid.copy()
    lines = []
    for i in range(cfg["branch"] + 1, cfg["end"] + 1):
        with np.load(old / f"{i}.npz") as data:
            z = dict(data)
        verify(w, h, port, z, i)
        h = restore(w, h, z)
        lines.append(z["edge"])
    g = np.concatenate([np.stack(lines[::-1], axis=1), origin], 1)
    g += np.arange(g.shape[1]).clip(max=len(lines))[None, :, None, None] * c.dt * c.flow
    print(
        name, "join", w.time, z["q"], len(h.release), abs(h.grid - g).max(), flush=True
    )
    check(h.grid - g)
    march(w, port, body, h, cfg["end"], cfg["branch"] + beats * c.period, out)


if __name__ == "__main__":
    conf, beats, *names = sys.argv[1:]
    cfg = json.load(open(conf))
    subsets = json.loads(os.getenv("CPU_SETS", "{}"))
    with ProcessPoolExecutor(len(names)) as pool:
        list(pool.map(coarse, [(cfg, n, int(beats), subsets.get(n)) for n in names]))
