"""Postprocess immutable two-layer force archives. Run as a module from project root."""

import json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from research.A2_5.transfer import stencil


def check(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def dot(a, b):
    return (a * b).sum(axis=(-2, -1))


def bdf(x, dt):
    return (1.5 * x[2:] - 2 * x[1:-1] + 0.5 * x[:-2]) / dt


def split(x, v, w):
    drive = np.cross(w[:, None, :], x)
    return drive, v - drive


def layers(H, ns, side, z):
    for cold in (False, True):
        maps = stencil(H, ns, cold)
        for key, a in zip("ABG", maps):
            check(a, z[f"{key}{side}{int(cold)}"])
        yield maps


def push(m, x, old):
    (a, b, _), (c, _, _) = m
    y = a @ x + b @ old
    y[0] = c @ x[0]
    return y


def pull(m, f):
    (a, b, _), (c, _, _) = m
    y = a.T @ f
    y[0] = c.T @ f[0]
    lag = b.T @ f
    lag[0] = 0
    return y, lag


def structural(d, segments, start, z, ix, R, w, dt, out, label):
    m = dict(np.load(d / "mesh.npz"))
    for key in ["X", "e", "tr", "dt"]:
        check(m[key], z[key])
    assert m["key"] == z["source"] and m["c"] == z["c"]
    front, rear = m["roots"]
    free = m["free"]
    assert not free[front].any() and np.array_equal(np.flatnonzero(free[rear]), [1, 4])
    raw = {k: [] for k in ["Xt", "V", "q", "beta", "rate", "phi", "slide", "rotation"]}
    n = int(m["N"])
    for j in [start // n, *[s for s in segments if s > start // n]]:
        with np.load(d / f"{j:02}.npz") as a:
            for k in raw:
                raw[k].append(a[k][-1:] if j == start // n else a[k])
    a = {k: np.concatenate(v) for k, v in raw.items()}
    for k, t in [("Xt", "x"), ("q", "q"), ("beta", "beta")]:
        check(a[k], z[t][ix])
    check(a["V"][:, :, :3], z["v"][ix])
    check(a["rate"], w[:, 1])
    check(a["Xt"][:, rear, 1] - m["X"][rear, 1], a["slide"])
    rot = a.pop("rotation")
    check(rot[:, front], R)
    check(rot[:, rear], Rotation.from_euler("y", a["phi"][:, None]).as_matrix())
    u = rot[1:] @ rot[:-1].swapaxes(-1, -2)
    inc = Rotation.from_matrix(u.reshape(-1, 3, 3)).as_rotvec().reshape(*u.shape[:2], 3)
    check((1.5 * inc[1:] - 0.5 * inc[:-1]) / dt, a["V"][2:, :, 3:])
    M = m["M"][free]
    p = m["modes"]
    assert M.min() > 0
    gram = p.T @ (M[:, None] * p)
    check(gram, np.eye(len(gram)), 1e-8)
    basis = np.zeros((*free.shape, p.shape[1]))
    basis[free] = p
    H = z["H"]
    ns = int(z["ns"])
    j = round(0.75 * ns)
    shapes = []
    for i, h in enumerate(m["hz"]):
        b = basis[:, :, i]
        grid = (H @ b[:, :3]).reshape(-1, ns + 1, 3)
        le = grid[0, :, 2]
        tw = grid[-1, :, 2] - le
        energy = (m["M"] * b**2).sum(1)
        shapes.append(
            dict(
                mode=i + 1,
                hz=h,
                tip=le[-1],
                leRms=np.linalg.norm(le) / np.sqrt(len(le)),
                tw75=tw[j],
                twMax=max(abs(tw)),
                rearAngle=b[rear, 4],
                slide=b[rear, 1],
                peakNode=energy.argmax(),
                peakMass=energy.max(),
                rearMass=energy[rear],
                rotMass=(m["M"][:, 3:] * b[:, 3:] ** 2).sum(),
                visible=np.linalg.norm(grid),
                gramError=abs(gram - np.eye(len(gram))).max(),
                preError=float(m["err"]),
            )
        )
    pd.DataFrame(shapes).to_csv(out / (label + "-modes.csv"), index=False)
    omega = (a["V"][:, :, 3:] - w[:, None]) @ R
    return (
        basis,
        lambda v: np.concatenate([v, omega], axis=2)[:, free] @ (M[:, None] * p),
        a["phi"] - a["beta"],
        a["slide"],
        rear,
    )


def run(job):
    cfg, out, label, start, beats = job
    begin = time.monotonic()
    root = Path(cfg["archive"])
    c = json.loads((root / "config.json").read_text())
    rigid = start is None
    path = Path(c["rigid"]) / "0" if rigid else root / label
    name = "rigid" if rigid else label.split("-")[0]
    z = dict(np.load(Path(cfg["source"]) / (name + ".npz")))
    n = c["period"]
    ns = c["ns"]
    nc = c["nc"]
    dt = float(z["dt"])
    check([z["ns"], z["nc"], dt], [ns, nc, 1 / (n * c["frequency"])])
    check(z["flowG"], c["flow"])
    check(z["CG"], np.zeros(3))
    t = pd.read_csv(path / "steps.csv")
    k = np.arange(n * beats + 1)
    old = np.maximum(k - 1, 0)
    check(t.step, k)
    check(t.phase, k % n)
    check(t.time, k * dt)
    ix = k % n if rigid else k + start - z["step"][0]
    if not rigid:
        check(t.source, k + start)
        check(t.source, z["step"][ix])
        for col, key in [("sourceTime", "t"), ("q", "q"), ("beta", "beta")]:
            check(t[col], z[key][ix])
    assert z["valid"][ix].all()
    q = z["q"][ix]
    beta = z["beta"][ix]
    gain = np.tan(max(z["beta"]))
    check(beta, np.arctan(gain * np.sin(q)))
    check(q - q[0] if not rigid else q, (k if not rigid else k % n) * 2 * np.pi / n)
    rate = 2 * np.pi * c["frequency"] * gain * np.cos(q) / (1 + (gain * np.sin(q)) ** 2)
    w = rate[:, None] * [0, 1, 0]
    R = Rotation.from_euler("y", beta[:, None]).as_matrix()
    x = z["x"][ix]
    v = z["v"][ix]
    drive, rel = split(x, v, w)
    D = dict(
        step=k,
        source=k + (start or 0),
        q=(q[0] + k * 2 * np.pi / n),
        beta=beta,
        rate=rate,
        Fz=t.Fz.to_numpy(),
        native=t.bdfPower.to_numpy(),
    )
    H = z["H"]
    j = round(0.75 * ns)
    if rigid:
        check(rel, np.zeros_like(rel))
        rel.fill(0)
        ext = np.arange(-2, len(k)) % n
        alt = bdf(z["x"][ext], dt) - drive
    else:
        ext = np.arange(ix[0] - 2, ix[-1] + 1)
        check(bdf(z["x"][ext], dt), v)
        rot = Rotation.from_euler("y", z["beta"][ext][:, None]).as_matrix()
        alt = bdf(z["x"][ext] @ rot, dt) @ R.swapaxes(1, 2)
        basis, project, D["rear"], D["slide"], rear = structural(
            Path(cfg["source"]) / (name + cfg["suffix"]),
            cfg["segments"],
            start,
            z,
            ix,
            R,
            w,
            dt,
            out,
            label,
        )
        coords = project(rel @ R)
        other = project(alt @ R)
        grid = H @ (x @ R)
        ch = grid[:, j + nc * (ns + 1)] - grid[:, j]
        D["tip"] = grid[:, ns, 2]
        D["twist"] = np.arctan2(ch[:, 2], ch[:, 1])
        for i, r in enumerate(coords.T):
            D[f"v{i+1}"] = r
    F = np.load(path / "forces.npy", mmap_mode="r")
    corners = np.load(path / "corners.npy", mmap_mode="r")
    assert F.shape == (len(k), 2 * ns * nc, 5, 3) and np.isfinite(F).all()
    zones = pd.read_csv(root / "regions/map.csv")
    check(zones.side, np.repeat([0, 1], ns * nc))
    comp = pd.read_csv(path / "components.csv")
    check(comp.step, np.repeat(k, 5))
    check(comp.term, np.tile(np.arange(5), len(k)))
    check(F.sum(1), comp[["Fx", "Fy", "Fz"]].to_numpy().reshape(len(k), 5, 3), 1e-8)
    terms = np.zeros((len(k), 5))
    scale = np.zeros(len(k))
    moment = np.zeros_like(terms[:, :, None] * np.ones(3))
    errors = {}

    def add(key, value):
        D[key] = D.get(key, 0) + value

    for s, T in enumerate(z["rowToG"]):
        order = np.arange(len(H)).reshape(-1, ns + 1)[:, :: 1 - 2 * s].ravel()
        check(z["order"][s], order)
        check(np.linalg.det(T) * w @ T, w[:, 1, None] * [1 - 2 * s, 0, 0])
        h = H[order]
        maps = list(layers(h, ns, s, z))
        origin = z["originG"][s]
        check(origin, [0, (1 - 2 * s) * json.loads(str(z["c"]))["root"], 0])
        check(h @ x @ T + origin, z["P" + str(s)][ix])
        check(h @ v @ T, z["V" + str(s)][ix])
        sl = slice(s * ns * nc, (s + 1) * ns * nc)
        f = F[:, sl].reshape(len(k), -1, 3)
        pos = push(maps, x, x[old]) @ T + origin + maps[0][2] * (dt * z["flowG"])
        cor = corners[:, :, sl]
        check(
            pos.reshape(len(k), -1, 5, 3)[:, :, :4],
            (cor + np.roll(cor, 1, axis=1)).transpose(0, 2, 1, 3) / 2,
        )
        moment += np.cross(pos, f).reshape(len(k), -1, 5, 3).sum(1)
        f = f @ T.T
        pw = lambda u: (f * push(maps, u, u[old])).sum(2)
        a, b = pw(drive), pw(rel)
        total = pw(v)
        terms += total.reshape(len(k), -1, 5).sum(1)
        scale += np.sum(abs(a) + abs(b), axis=1)
        D[f"side{s}"] = total.sum(1)
        for key, y in [("drive", a), ("shape", b), ("total", total), ("alt", pw(alt))]:
            add(key, y.sum(1))
            D[key + str(s) + "wing"] = y.sum(1)
        masks = {
            f"z{i}": np.repeat(zones.zone.to_numpy()[sl] == i, 5) for i in range(3)
        }
        for key, mask in masks.items():
            add(key, b[:, mask].sum(1))
        for layer, (force, idx) in enumerate(zip(pull(maps, f), [k, old])):
            for key, u in [("drive", drive), ("shape", rel), ("total", v)]:
                add("node" + key, dot(force, u[idx]))
            if rigid:
                continue
            tag = "AB"[layer]
            I = [stencil(np.eye(len(h)), ns, cold) for cold in (False, True)]
            gf = pull(I, f)[layer]
            neg = gf.transpose(0, 2, 1) @ np.minimum(h, 0)
            neg = neg.transpose(0, 2, 1)
            add("negative", dot(neg, rel[idx]))
            gr = grid[idx][:, order]
            select = order % (ns + 1) == j
            twist = np.cross([1, 0, 0], gr[:, select] - grid[idx, j, None])
            add("twistQ" + tag, dot(gf[:, select] @ R[idx], twist))
            add("slideQ" + tag, force[:, rear, 1])
            add("slideP", force[:, rear, 1] * rel[idx, rear, 1])

            def general(load):
                return (load @ R[idx]).reshape(len(k), -1) @ basis[:, :3].reshape(
                    -1, basis.shape[-1]
                )

            Q = general(force)
            for i, u in enumerate(Q.T):
                add(f"Q{i+1}" + tag, u)
                add(f"P{i+1}" + tag, u * coords[idx, i])
                add(f"altP{i+1}", u * other[idx, i])
            for key, load in [
                ("negative", neg),
                *(
                    (key, pull(maps, f * mask[None, :, None])[layer])
                    for key, mask in masks.items()
                ),
            ]:
                for i, u in enumerate(general(load).T):
                    add(key + f"Q{i+1}" + tag, u)
            add("res" + tag, dot(force, rel[idx]) - (Q * coords[idx]).sum(1))
            add("altres", dot(force, alt[idx]) - (Q * other[idx]).sum(1))
    check(moment, comp[["Mx", "My", "Mz"]].to_numpy().reshape(len(k), 5, 3), 1e-8)
    if not rigid:
        for i in range(basis.shape[-1]):
            key = f"Q{i+1}"
            for tag in "AB":
                check(sum(D[f"z{l}" + key + tag] for l in range(3)), D[key + tag], 1e-8)
            D[f"P{i+1}"] = D[f"P{i+1}A"] + D[f"P{i+1}B"]
        D["res"] = D["resA"] + D["resB"]
    errors.update(
        split=D["total"] - D["drive"] - D["shape"],
        archive=D["total"] - t.power.to_numpy(),
        component=np.abs(terms - comp.power.to_numpy().reshape(-1, 5)).sum(1),
        region=D["shape"] - D["z0"] - D["z1"] - D["z2"],
    )
    for key in ["drive", "shape", "total"]:
        errors[key] = D[key] - D["node" + key]
    rows = []
    for key, e in errors.items():
        ratio = abs(e) / np.maximum(scale, np.finfo(float).tiny)
        rows.append(
            dict(
                test=key,
                maximum=max(abs(e)),
                step=abs(e).argmax(),
                relative=max(ratio),
                worst=ratio.argmax(),
                absoluteAtWorst=abs(e[ratio.argmax()]),
                scale=scale[ratio.argmax()],
            )
        )
        assert max(ratio) <= 1e-9, rows[-1]
    pd.DataFrame(rows).to_csv(out / (label + "-errors.csv"), index=False)
    pd.DataFrame(D).to_csv(out / (label + ".csv"), index=False)
    print(label, len(k), time.monotonic() - begin, flush=True)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=False)
    cfg = json.loads(path.read_text())
    c = json.loads((Path(cfg["archive"]) / "config.json").read_text())
    run((cfg, out, "R0", None, c["beats"][0]))
    jobs = [
        (cfg, out, w + "-" + tag, start, (c["end"] - start) // c["period"])
        for w in c["packages"]
        for tag, start in zip("FS", c["start"])
    ]
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        list(pool.map(run, jobs))
