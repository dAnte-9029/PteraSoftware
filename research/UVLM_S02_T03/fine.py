"""Independent cold start, shared upstream path and refinement fork."""

import sys, json, time, datetime
from pathlib import Path
import numpy as np
import replay
from interface import weights, panels
from transfer import extend_corner
from march import clock, Port, Wing, log, ry, independent, commit, bodies
from screening import screen, invalid
from fluid import S, Flow, check, peak, finite, mirror, norm
from chain import march, root, save, settings, prefix


def setup(cfg):
    name = cfg["fine"]
    data = Path(cfg["source"])
    folder = data / (name + cfg["fineSuffix"])
    m = dict(np.load(folder / "mesh.npz"))
    c = S(**json.load(open(Path(cfg["archive"]) / "config.json")))
    with np.load(data / (name + cfg["suffix"]) / "mesh.npz") as coarse:
        for k in m:
            if k not in ("key", "N", "dt"):
                np.testing.assert_array_equal(m[k], coarse[k])
        assert coarse["N"] * 2 == m["N"] and coarse["dt"] == 2 * m["dt"]
    c.dt = c.reference["dt"] / 2
    c.period *= 2
    c.flow = np.array(c.flow)
    c.seed = False
    c.chord = c.reference["chord"]
    c.first = c.start[0] * 2
    c.fork = cfg["branch"] * 2
    check([c.dt - m["dt"], c.frequency - m["f"], c.period - m["N"]])
    w = Wing(json.loads(str(m["c"])), float(m["h"]) / 1000, True, False)
    for k in ["X", "e", "tr", "M", "free", "props", "roots"]:
        check(getattr(w, k) - m[k].astype(float))
    a, b = w.c["ribs"][0][0], w.c["rear"]
    y = np.interp(a, *np.array(w.c["edge"]).T)
    W = weights(w.X[:, :2], w.tr, np.array([[0, b], [a, b], [a, y]])).toarray()
    H, f = panels(w.c, dict(x=w.X, tr=w.tr), c.ns, c.nc)[:2]
    grid = extend_corner(H.toarray(), w.X, W)
    with np.load(data / (name + ".npz")) as z:
        port = Port(c, z)
        check(port.H - grid)
        check(f - port.faces)
        port.H = grid
    return folder, w, port, bodies(data / cfg["body"], cfg["mount"], w.c["root"])


def source(folder, w, c, first, last):
    for segment in range(first // c.period, last // c.period + 1):
        with np.load(folder / f"{segment:02}.npz") as data:
            if segment == first // c.period:
                w.restore({k: data[k] for k in w.save()})
                check(w.time - first * c.dt)
                yield first, {
                    k: data[k][-1] for k in ("film", "q", "beta", "rate", "err")
                }
                continue
            z = dict(data)
        assert len(z["Xt"]) == c.period
        for j, x in enumerate(z["Xt"]):
            i = (segment - 1) * c.period + j + 1
            r, v = z["rotation"][j], z["V"][j]
            delta = np.c_[x - w.x, log(r @ w.r.transpose(0, 2, 1))]
            check(v - (1.5 * delta - 0.5 * w.delta) / c.dt)
            acc = (1.5 * v - 2 * w.vel + 0.5 * w.prev) / c.dt
            check(acc - z["acc"][j], 1e-8)
            check(r[w.roots[1]] - ry(z["phi"][j]))
            check(r[w.roots[0]] - ry(z["beta"][j]))
            g, _, o = w.system(x, r, c.dt)
            res = g + w.M * acc
            check(res[w.free], 2e-7)
            check(res[w.roots] - z["root"][j])
            check([o[k] - z[k][j] for k in ("U", "loss")])
            w.x, w.r, w.angle, w.delta, w.prev, w.vel, w.time = (
                x,
                r,
                z["phi"][j],
                delta,
                w.vel,
                v,
                i * c.dt,
            )
            yield i, {k: z[k][j] for k in ("film", "q", "beta", "rate", "err")}
        for k, val in w.save().items():
            check(val - z[k])
        w.restore({k: z[k] for k in w.save()})


def startup(k, x, h, c):
    old = h.surface if k else x
    s = replay.geometry(x, old, c, not k)
    grid = (
        np.zeros_like(s.edge[:, None])
        if not k
        else np.concatenate(
            [s.edge[:, None], (h.grid if k > 1 else s.edge[:, None]) + c.dt * c.flow], 1
        )
    )
    wake = replay.wake(grid, h.release, k, c)
    last = h.gamma if k else np.zeros(s._num_panels)
    prev = h.points if k else s.points
    replay.solve(s, k, c, prev, last, None, wake)
    scale = peak(s.gamma)
    if scale:
        check(mirror(s.gamma, c) / scale, 1e-7)
    else:
        check(s.gamma, 0)
    s.release = s.gamma.reshape(2, c.nc, c.ns)[:, -1]
    s.diag.update(
        nativePower=((s.points - prev).transpose(1, 0, 2) * s.F).sum() / c.dt,
        ageMax=k * c.dt,
    )
    return s


def replay_step(i, w, port, body, h, o):
    tick = time.monotonic()
    c = port.c
    k = i - c.first
    surface = port.surface(w.x)
    if k < 3:
        s = startup(k, surface, h, c)
    else:
        flow = Flow(c, h)
        s = flow.solve(surface, True)
        flow.audit(s)
        if k == 3 or i % c.period in (0, c.period // 4, 3 * c.period // 4):
            s.surface = surface
            s.diag.update(independent(h, s, flow, port))
    F = s.F.sum((0, 1))
    M = np.cross(s.points.transpose(1, 0, 2), s.F).sum((0, 1))
    scale = norm(s.F).sum()
    odd = max(abs(F[1]), peak(M[[0, 2]]) / norm(s.points).max())
    sym = odd / scale if scale else odd
    check(sym, 1e-7)
    s.diag["mirror"] = max(sym, s.diag.get("mirror", 0))
    s.diag.update(thrust=-F[0], Fz=F[2], My=M[1])
    old = h.x if k else w.x
    if scale:
        s.load = port.wrench(w.x, s, True)
        port.powers(s, w.x, old, w.vel[:, :3], h.vel[:, :3] if k else w.vel[:, :3])
    else:
        # A flat cold start can have identically zero load and zero scale.
        check(s.F, 0)
        s.diag.update(wrench=0.0, workError=0.0, power=0.0, material=0.0)
    d = screen(port, w, old, body, o)
    finite(list(d.values()), list(s.diag.values()))
    return dict(
        step=i,
        sourceResidual=o["err"],
        x=w.x,
        vel=w.vel,
        surface=surface,
        shift=c.dt * c.flow,
        **{
            key: getattr(s, key)
            for key in ("F", "points", "edge", "corners", "gamma", "release")
        },
        **s.diag,
        **d,
        wall=time.monotonic() - tick,
        stamp=datetime.datetime.now().astimezone().isoformat(),
    )


def run(cfg, mode, beats):
    folder, w, port, body = setup(cfg)
    c = port.c
    out = root / (cfg["fine"] + "fineA")
    assert mode in ("pre", "A", "C") and 2 <= beats <= 4
    assert mode == "C" or beats == 2
    settings(cfg, out, cfg["fine"], [__file__, Path(cfg["feed"]) / "wake.so"])
    h = S(release=np.empty((0, 2, c.ns)), grid=np.empty((2, 0, c.ns + 1, 3)))
    last = 2 * cfg["end"] if mode == "A" else c.fork
    if mode != "C":
        prefix(out, c.first, 2 * cfg["end"])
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
            assert z["step"] == i and not invalid(z)
        else:
            assert mode == "pre" or mode == "A" and i > c.fork
            z = replay_step(i, w, port, body, h, o)
            if invalid(z):
                save(out / f"rejected{i}.npz", z)
                raise ArithmeticError(("geometry", i))
            save(p, z)
            if i % 50 == 0 or i <= c.first + 3 or i == last:
                print(i, z["stamp"], z["wall"], z["normalRel"], flush=True)
        if i == c.first + 1:
            h.grid = z["edge"][:, None]
        h = commit(h, z)
    if mode == "C":
        dest = root / (cfg["fine"] + "fineC")
        settings(cfg, dest, cfg["fine"], [__file__, out / "run.json"])
        march(w, port, body, h, c.fork, c.fork + beats * c.period, dest)


if __name__ == "__main__":
    run(json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3]))
