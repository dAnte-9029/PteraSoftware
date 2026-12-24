"""Checkpointed same-history branch. Inputs are immutable. All outputs local."""

import hashlib, json, sys, time, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import replay
from fluid import S, check, peak, lattice, finite, norm
from model import Wing, log, ry
from wing import drive
from screening import bodies, screen, invalid
from coupling import Port, advance


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clock(i, c, w):
    q = (i * c.dt * c.frequency - 1) * 2 * np.pi
    return q, *drive(w.c, q, 2 * np.pi * c.frequency)[:2]


def init(cfg, name, start):
    data = Path(cfg["source"])
    archive = Path(cfg["archive"])
    path = archive / (name + "-F")
    folder = data / (name + cfg["suffix"])
    c = S(**json.load(open(archive / "config.json")))
    c.dt = c.reference["dt"]
    c.chord = c.reference["chord"]
    c.flow = np.array(c.flow)
    c.seed = False
    k = start - c.start[0]
    assert cfg["branch"] <= start < cfg["end"] and k >= 2
    m = dict(np.load(folder / "mesh.npz"))
    package = data / (name + ".npz")
    assert digest(package) == c.packages[name][1]
    with np.load(package) as z:
        assert z["source"] == m["key"] and m["c"] == z["c"]
        check(z["flowG"] - c.flow)
        check(z["CG"])
        port = Port(c, z)
    w = Wing(json.loads(str(m["c"])), float(m["h"]) / 1000, True, False)
    for key in ["X", "e", "tr", "M", "free", "props", "roots"]:
        np.testing.assert_allclose(getattr(w, key), m[key], rtol=0, atol=1e-13)
    check([float(m["dt"]) - c.dt, float(m["f"]) - c.frequency, int(m["N"]) - c.period])
    assert m["skin"] and not m["fixed"]
    seg = (start - 1) // c.period + 1
    j = (start - 1) % c.period
    with np.load(folder / f"{seg:02}.npz") as z:
        x = z["Xt"][j - 2 : j + 1]
        v = z["V"][j - 2 : j + 1]
        r = z["rotation"][j - 2 : j + 1]
        inc = lambda i: np.c_[x[i] - x[i - 1], log(r[i] @ r[i - 1].transpose(0, 2, 1))]
        state = dict(
            x=x[-1],
            r=r[-1],
            vel=v[-1],
            prev=v[-2],
            delta=inc(2),
            angle=z["phi"][j],
            time=start * c.dt,
        )
        check((1.5 * inc(2) - 0.5 * inc(1)) / c.dt - v[-1])
        if j == c.period - 1:
            for key, val in state.items():
                check(val - z[key])
            state = {key: z[key] for key in state}
        w.restore(state)
        check(w.r[w.roots[1]] - ry(w.angle))
        check(
            np.array(clock(start, c, w)) - [z[key][j] for key in ["q", "beta", "rate"]]
        )

    def hist(key):
        return np.load(path / (key + ".npy"), mmap_mode="r")[: k + 1].copy()

    gamma, edge, release = map(hist, ["gamma", "edge", "release"])
    check(release - gamma.reshape(k + 1, 2, c.nc, c.ns)[:, :, -1], 0)
    grid = (
        edge[np.arange(k, -1, -1).clip(1)].transpose(1, 0, 2, 3)
        + np.arange(k + 1)[None, :, None, None] * c.dt * c.flow
    )
    old = port.surface(x[-2])
    surface = port.surface(w.x)
    s = lattice(surface, old, c)
    check(s.corners - hist("corners")[-1])
    check(s.edge - grid[:, 0])
    t = pd.read_csv(path / "steps.csv", nrows=k + 1)
    check(t.source.to_numpy() - np.arange(c.start[0], start + 1))
    check(
        [
            t.q.iloc[-1] - clock(start, c, w)[0],
            t.sourceTime.iloc[-1] - w.time,
            t.oldest.iloc[-1] - k * c.dt,
        ]
    )
    with np.load(package) as z:
        j = start - int(z["step"][0])
        assert z["valid"][j] and not z["flags"][j, 2]
        check(w.x - z["x"][j])
        check(w.vel[:, :3] - z["v"][j])
        for side in range(2):
            check(surface[side] - z["P" + str(side)][j])
    body = bodies(data / cfg["body"], cfg["mount"], w.c["root"])
    h = S(
        x=w.x,
        vel=w.vel,
        points=s.points,
        surface=surface,
        gamma=gamma[-1],
        release=release,
        grid=grid,
    )
    return w, port, body, h


def commit(h, z):
    return S(
        x=z["x"],
        vel=z["vel"],
        points=z["points"],
        surface=z["surface"],
        gamma=z["gamma"],
        release=np.concatenate([h.release, z["release"][None]]),
        grid=np.concatenate([z["edge"][:, None], h.grid + z["shift"]], 1),
    )


def restore(w, h, z):
    w.restore({k: z[k] for k in w.save()})
    return commit(h, z)


def balances(w, o, load):
    r = o["root"].copy()
    r[w.free[w.roots]] = 0
    total = np.c_[load, np.zeros_like(load)]
    total[w.roots] += r
    diff = w.M * o["acc"] - total
    linear = diff[:, :3].sum(0)
    angular = (np.cross(w.x, diff[:, :3]) + diff[:, 3:]).sum(0)
    return dict(
        rootPower=(r * w.vel[w.roots]).sum(),
        lin=norm(linear),
        ang=norm(angular),
        front=r[0, 4],
        rear=o["phi"] - o["beta"],
        slide=o["slide"],
    )


def compare(cfg, name, i, w, s, o, flow):
    a = Path(cfg["archive"]) / (name + "-F")
    c = flow.c
    k = i - c.start[0]
    seg = (i - 1) // c.period + 1
    j = (i - 1) % c.period
    folder = Path(cfg["source"]) / (name + cfg["suffix"])
    t = pd.read_csv(a / "steps.csv").iloc[k]

    def ref(key):
        return np.load(a / (key + ".npy"), mmap_mode="r")[k]

    with np.load(folder / f"{seg:02}.npz") as z:
        errors = {
            key: peak(v - z[key][j])
            for key, v in [
                ("Xt", w.x),
                ("V", w.vel),
                ("rotation", w.r),
                ("root", o["root"]),
                ("phi", w.angle),
                ("U", o["U"]),
            ]
        }
    errors.update(
        {
            key: peak(getattr(s, key) - ref(key))
            for key in ["gamma", "corners", "edge", "release"]
        }
    )
    errors["forces"] = peak(s.F - ref("forces"))
    for key in ["thrust", "Fz", "My", "power"]:
        errors[key] = abs(s.diag[key] - t[key])
    errors["native"] = abs(s.diag["nativePower"] - t.bdfPower)
    limits = dict(
        Xt=1e-10,
        V=1e-7,
        rotation=1e-9,
        root=1e-6,
        phi=1e-9,
        U=1e-8,
        gamma=1e-8,
        corners=1e-10,
        edge=1e-10,
        release=1e-8,
        forces=1e-6,
        thrust=1e-5,
        Fz=1e-5,
        My=1e-5,
        power=1e-4,
        native=1e-4,
    )
    print("B", i, errors, flush=True)
    for key, value in errors.items():
        check(value, limits[key])
    return {"B_" + k: v for k, v in errors.items()}


def independent(h, s, flow, port):
    c = port.c
    other = replay.geometry(s.surface, h.surface, c, False)
    replay.solve(other, len(h.release), c, h.points, h.gamma, None, flow.w)
    d = {
        key: peak(getattr(other, key) - getattr(s, key))
        for key in ["F", "gamma", "points", "corners"]
    }
    print("native", d, other.diag, flush=True)
    for v in d.values():
        check(v, 1e-8)
    return {"native_" + k: v for k, v in d.items()}


def attempt(w, h, port, body, i, feedback, tol, validate, baseline):
    c = port.c
    t = time.monotonic()
    q, beta, rate = clock(i, c, w)
    flow, s, o, trace = advance(w, port, h, beta, feedback, tol)
    cost = time.monotonic() - t
    s.surface = port.surface(w.x)
    d = dict(
        step=i,
        q=q,
        beta=beta,
        rate=rate,
        **s.diag,
        **screen(port, w, h.x, body, o),
        **balances(w, o, s.load * int(feedback)),
    )
    finite(list(d.values()))
    if validate:
        d.update(independent(h, s, flow, port))
    if not feedback:
        d.update(compare(*baseline, i, w, s, o, flow))
    d.update(
        cost=cost,
        wall=time.monotonic() - t,
        stamp=datetime.datetime.now().astimezone().isoformat(),
    )
    return dict(
        **w.save(),
        **{k: o[k] for k in ["root", "energy", "U", "loss", "acc", "film", "beam"]},
        **{
            k: getattr(s, k)
            for k in [
                "points",
                "surface",
                "corners",
                "edge",
                "gamma",
                "release",
                "F",
                "load",
            ]
        },
        shift=c.dt * c.flow,
        trace=trace,
        **d,
    )


def run(config, name, mode, start, end, out, tol=1e-7, base=None):
    cfg = json.load(open(config))
    assert mode in ("B", "C", "tight") and start < end <= cfg["end"]
    begin = cfg["branch"] if mode != "B" else start
    assert mode != "C" or start == begin
    assert mode == "C" or end - start <= 12
    w, port, body, h = init(cfg, name, begin)
    out = Path(out)
    out.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(
        "".join(
            digest(p)
            for p in [
                config,
                "private/inputs.sha256",
                "private/wake.so",
                "march.py",
                "coupling.py",
                "fluid.py",
                "screening.py",
            ]
        ).encode()
    ).hexdigest()
    settings = dict(fingerprint=fingerprint, mode=mode, tol=tol, case=name, start=start)
    file = out / "run.json"
    if file.exists():
        assert json.load(open(file)) == settings
    else:
        file.write_text(json.dumps(settings))
    if start != begin:
        for i in range(begin + 1, start + 1):
            with np.load(Path(base) / f"{i}.npz") as z:
                h = restore(w, h, z)
    for i in range(start + 1, end + 1):
        p = out / f"{i}.npz"
        if p.exists():
            with np.load(p) as z:
                assert z["step"] == i
                h = restore(w, h, z)
            continue
        old = w.save()
        try:
            z = attempt(
                w,
                h,
                port,
                body,
                i,
                mode != "B",
                tol,
                i == start + 1
                or i % port.c.period in (0, port.c.period // 4, 3 * port.c.period // 4),
                (cfg, name),
            )
            if invalid(z):
                with (out / f"rejected{i}.npz").open("xb") as f:
                    np.savez(f, **z)
                raise ArithmeticError(
                    ("geometry", i, {k: v for k, v in z.items() if np.ndim(v) == 0})
                )
            hnew = commit(h, z)
            with p.with_suffix(".tmp").open("xb") as f:
                np.savez(f, **z)
            p.with_suffix(".tmp").rename(p)
            h = hnew
        except BaseException:
            w.restore(old)
            raise
        if i % 20 == 0 or i <= start + 3 or i == end:
            print(
                i,
                z["stamp"],
                z["wall"],
                z["iterations"],
                z["nFull"],
                z["residual"],
                z["Fz"],
                z["refjac"],
                z["lin"],
                z["ang"],
                flush=True,
            )


if __name__ == "__main__":
    conf, label, mode, start, end, out, *opts = sys.argv[1:]
    run(
        conf,
        label,
        mode,
        int(start),
        int(end),
        out,
        *([float(opts[0]), *opts[1:]] if opts else []),
    )
