"""Signed phase and strip balances and wake-only incidence at material panels."""

import sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from fluid import check, aero, lattice, norm
from replay import wake
from history import read
from chain import save, digest


def product(a, b):
    return np.sum(a * b, axis=-1)


def regions(phase, rate, limit):
    up = rate >= 0
    high = abs(rate) >= 0.75 * limit
    turns = abs(rate) <= 0.25 * limit
    return np.where(
        turns,
        np.where(phase < 180, "top", "bottom"),
        np.where(
            up, np.where(high, "fastUp", "up"), np.where(high, "fastDown", "down")
        ),
    )


def strip(a, c):
    right, left = (
        a.reshape(len(a), 2, c.nc, c.ns, *a.shape[2:])
        .sum(2)
        .transpose(1, 0, 2, *range(3, a.ndim + 1))
    )
    return right + left[:, ::-1]


def fields(h):
    c, D, o = h.c, h.D, h.o
    n = c.nc * c.ns
    f = o["F"][2:]
    T = strip(-f[:, :, :, 0], c)
    # Reindex the two lateral legs on the reflected wing for material-side totals.
    t = f.copy()
    t[:, n:] = t[:, n:, :][:, :, [2, 1, 0, 3, 4]]
    sided = strip(-t[:, :, :, 0], c)
    v = o["vel"][:, :, :3]
    p = []
    for j, (a, b, _) in enumerate(h.port.maps):
        u = (a @ v[2:] + b @ v[1:-1]) @ h.port.T[j]
        p.append(-product(u.reshape(len(f), n, 5, 3), f[:, j * n : (j + 1) * n]).sum(2))
    power = strip(np.concatenate(p, axis=1), c)
    check(T.sum((1, 2)) - D["thrust"][1:], 1e-9)
    check(sided.sum((1, 2)) - D["thrust"][1:], 1e-9)
    check(power.sum(1) - D["power"][1:], 1e-9)
    return T, sided, power


def query(h, i, endpoints, releases, idx, rb):
    o, c = h.o, h.c
    x, old = [h.port.surface(o["x"][j]) for j in (i + 1, i)]
    s = lattice(x, old, c)
    cp = s.points[4, idx]
    k = c.branch - c.first + i
    check(s.edge - endpoints[k])
    j = np.arange(k, -1, -1)
    grid = (
        endpoints[j.clip(1)].transpose(1, 0, 2, 3)
        + (k - j)[None, :, None, None] * c.dt * c.flow
    )
    w, g, r, t = wake(grid, releases, k, c)
    counts = np.zeros(3, np.int64)
    velocity = aero.collapsed_velocities_from_ring_vortices
    induced = velocity(cp, *w, g, r, counts, t, c.nu)
    bound = velocity(
        cp, *s.corners[[-1, 0, 1, 2]], o["gamma"][i + 1], rb, counts, None, c.nu
    )
    if counts.any():
        raise ArithmeticError(counts)
    normal = s.normal[idx]
    mat = h.port.cp[idx]
    R = Rotation.from_euler("y", o["beta"][i : i + 2, None]).as_matrix()
    pos = mat @ o["x"][i : i + 2]
    body = pos @ R
    T = h.port.T[0]
    move = (pos[1] - pos[0]) @ T / c.dt
    drive = (body.mean(0) @ (R[1] - R[0]).T) @ T / c.dt
    rel = ((body[1] - body[0]) @ R.mean(0).T) @ T / c.dt
    check(move - drive - rel, 1e-9)
    check(cp - pos[1] @ T - h.port.origin[0])
    flow = c.flow - move + induced
    residual = product(flow + bound, normal)
    check(residual, 1e-8 * max(norm(move).max(), norm(c.flow)))
    panels = x[0, h.port.faces[idx]]
    tangent = panels[:, 1] + panels[:, 2] - panels[:, 0] - panels[:, 3]
    tangent = tangent / norm(tangent)[:, None]
    check(product(normal, tangent))
    un = product(normal, flow)
    uc = product(tangent, flow)
    span = idx % c.ns
    surf = (h.port.H @ o["x"][i + 1] @ R[1]).reshape(c.nc + 1, c.ns + 1, 3)
    ch = surf[-1] - surf[0]
    ch = (ch[span] + ch[span + 1]) / 2
    gamma = o["gamma"][i + 1, idx]
    rate = (gamma - o["gamma"][i, idx]) / c.dt
    alpha = np.degrees(np.arctan2(un, uc))
    result = dict(
        station=(span + 0.5) / c.ns,
        step=c.branch + i,
        phase=i % c.period * 360 / c.period,
        theta=np.degrees(np.arctan2(ch[:, 2], ch[:, 1])),
        alpha=alpha,
        un=un,
        uc=uc,
        low=np.hypot(un, uc) < 0.1 * norm(c.flow),
        reverse=uc <= 0,
        weak=abs(un) < 0.01 * norm(c.flow),
        gamma=gamma,
        dgamma=rate,
        normalError=residual,
        cpThrust=-o["F"][i + 1, idx, :, 0].sum(1),
        unsteady=c.rho * rate * s.area[idx] * normal[:, 0],
    )
    check(result["unsteady"] + o["F"][i + 1, idx, 4, 0])
    for key, u in dict(
        N=normal,
        drive=drive,
        rel=rel,
        wake=induced,
        bound=bound,
        U=flow,
        point=cp,
        tangent=tangent,
    ).items():
        for j, ax in enumerate("xyz"):
            result[key + ax] = u[:, j]
    return result


def analyze(h, mode, beats):
    c, D = h.c, h.D
    T, sided, power = fields(h)
    phase = np.arange(1, len(T) + 1) % c.period * 360 / c.period
    group = regions(phase, D["rate"][1:], abs(D["rate"]).max())
    saved = h.fluid(c.first, c.branch + len(T), ["edge", "release"])
    rb = np.zeros((2 * c.ns * c.nc, 4))
    rb.reshape(2, c.nc, c.ns, 4)[:, -1, :, 3] = 0.03 * c.chord
    cols = np.floor(c.ns * np.array([0.25, 0.50, 0.75, 0.90])).astype(int)
    idx = cols + (c.nc // 2 - 1) * c.ns
    h.folder.mkdir(exist_ok=True)
    for beat in range(1, beats + 1):
        end = beat * c.period
        start = end - c.period
        sl = slice(start, end)
        marker = h.folder / f"strip{beat}.npz"
        fp = digest(__file__) + digest("history.py") + digest("private/inputs.sha256")
        if marker.exists():
            with np.load(marker) as data:
                assert data["fp"] == fp
                check(data["T"] - T[sl])
            continue
        rows = []
        for j in range(start, end):
            row = query(h, j + 1, saved["edge"], saved["release"], idx, rb)
            row.update(region=group[j], thrust=T[j, cols].sum(1), power=power[j, cols])
            rows.append(pd.DataFrame(row))
        pd.concat(rows).to_csv(h.folder / f"local{beat}.csv", index=False)
        save(
            marker,
            dict(
                T=T[sl],
                sided=sided[sl],
                power=power[sl],
                phase=phase[sl],
                region=group[sl],
                fp=fp,
            ),
        )
        print(h.folder, beat, flush=True)


def job(args):
    cfg, name, fine, mode, beats = args
    h = read(cfg, name, fine, mode, beats)
    analyze(h, mode, beats)


if __name__ == "__main__":
    conf, *cases = sys.argv[1:]
    cfg = json.load(open(conf))
    jobs = [
        (cfg, w, bool(int(f)), mode, int(n))
        for w, f, mode, n in (a.split(",") for a in cases)
    ]
    with ProcessPoolExecutor(min(2, len(jobs))) as pool:
        list(pool.map(job, jobs))
