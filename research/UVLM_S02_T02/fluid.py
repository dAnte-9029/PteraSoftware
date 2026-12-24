"""Vectorized joint UVLM with immutable wake history. SI, row vectors in G."""

import ctypes, os
from pathlib import Path
import numpy as np
from replay import S, norm, aero, wake, proximity


def peak(x):
    return float(np.abs(x).max(initial=0.0))


def check(x, tol=1e-10):
    if not peak(x) <= tol:
        raise ArithmeticError((peak(x), tol))


def finite(*xs):
    if not all(np.isfinite(x).all() for x in xs):
        raise FloatingPointError("nonfinite trial")


def pack(w, c):
    p, g, r, t = w
    a, b = np.vstack(p), np.vstack(p[1:] + p[:1])
    l = norm(b - a)
    if l.min() <= aero.EPS:
        raise ArithmeticError("degenerate wake")
    core = np.maximum(r.T.ravel(), aero.CORE_FRACTION * l) ** 2 + aero.FOUR_LAMB * (
        c.nu + aero.SQUIRE * abs(np.tile(g, 4))
    ) * np.tile(t, 4)
    v = np.ascontiguousarray(
        np.vstack([a.T, b.T, np.tile(g, 4) / aero.FOUR_PI, l * l * core])
    )
    finite(v)
    return v, dict(
        wakeMin=l.min(),
        coreMin=np.sqrt(core.min()),
        coreMax=np.sqrt(core.max()),
        ageMax=t.max(),
    )


def batch(x, v, threads):
    ptr = np.ctypeslib.ndpointer(np.float64, 2, flags="C_CONTIGUOUS")
    if not hasattr(batch, "lib"):
        batch.lib = ctypes.CDLL(
            str(Path(__file__).resolve().parent / "private/wake.so")
        )
        batch.lib.velocity.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ptr,
            ptr,
            ptr,
            ctypes.c_int,
        ]
        batch.lib.velocity.restype = None
    assert x.shape[1] == 3 and v.shape[0] == 8 and threads > 0
    out = np.empty_like(x, order="C")
    batch.lib.velocity(len(x), v.shape[1], np.ascontiguousarray(x), v, out, threads)
    finite(out)
    return out


def corners(a):
    return np.stack(
        [
            v.reshape(-1, 3)
            for v in (a[:, :-1, 1:], a[:, :-1, :-1], a[:, 1:, :-1], a[:, 1:, 1:])
        ]
    )


def lattice(x, old, c):
    a = x.reshape(2, -1, c.ns + 1, 3)
    fr, fl, bl, br = corners(a)
    cross = np.cross(fr - bl, fl - br)
    area = norm(cross) / 2
    if area.min() <= aero.EPS:
        raise ArithmeticError("area")
    right = br + 0.25 * (fr - br)
    cp = right + 0.5 * (fl + 0.75 * (bl - fl) - right)
    edge = (
        a[:, -1]
        + (c.flow - (a[:, -1] - old.reshape(a.shape)[:, -1]) / c.dt) * c.dt * 0.25
    )
    # Preserve the native arithmetic on both sides of a shared span station.
    R = br + 0.75 * (fr - br)
    L = fl + 0.25 * (bl - fl)

    def back(front, tail):
        return np.concatenate(
            [front.reshape(2, c.nc, c.ns, 3)[:, 1:], tail[:, None]], 1
        ).reshape(-1, 3)

    cor = np.stack([R, L, back(L, edge[:, :-1]), back(R, edge[:, 1:])])
    legs = cor - np.roll(cor, 1, axis=0)
    mid = (cor + np.roll(cor, 1, axis=0)) / 2
    if norm(legs).min() <= aero.EPS:
        raise ArithmeticError("bound segment")
    return S(
        points=np.concatenate([mid, cp[None]]),
        edge=edge,
        corners=cor,
        legs=legs,
        area=area,
        normal=cross / (2 * area[:, None]),
    )


def effective(g, last, c):
    a = g.reshape(2, c.nc, c.ns)
    u = np.tile(a, (4, 1, 1, 1))
    for i, axis, sign in [(0, 2, 1), (1, 1, -1), (2, 2, -1), (3, 1, 1)]:
        j = [slice(None)] * 3
        j[axis] = slice(None, -1) if sign == 1 else slice(1, None)
        ix = tuple(j)
        u[i][ix] = (a - np.roll(a, -sign, axis=axis))[ix] * 0.5
    u[3, :, -1] -= last.reshape(a.shape)[:, -1]
    return u.reshape(4, -1)


def mirror(x, c):
    a, b = x.reshape(2, c.nc, c.ns, *x.shape[1:])
    return peak(a - b[:, ::-1])


class Flow:
    def __init__(self, c, h):
        self.c, self.h = c, h
        n = 2 * c.nc * c.ns
        self.rb = np.zeros((n, 4))
        self.rb.reshape(2, c.nc, c.ns, 4)[:, -1, :, 3] = 0.03 * c.chord
        self.grid = np.concatenate([h.grid[:, :1], h.grid + c.dt * c.flow], 1)
        self.w = wake(self.grid, h.release, len(h.release), c)

        # Only the newest row depends on the trial. Pack the remainder once.
        p, g, r, t = self.w
        row = np.arange(len(g)) % (len(g) // 2) // c.ns
        mask = row >= min(32, len(h.release) - 1)
        young = (row > 0) & ~mask
        self.young, meta = pack(
            ([a[young] for a in p], g[young], r[young], t[young]), c
        )
        self.v, self.diag = pack(([a[mask] for a in p], g[mask], r[mask], t[mask]), c)
        self.diag["wakeMin"] = min(self.diag["wakeMin"], meta["wakeMin"])
        self.threads = int(os.environ.get("WAKE_THREADS", 8))
        self.cache = None
        self.full = 0
        ids = np.arange(4 * n).reshape(4, 2, c.nc, c.ns)
        ids[3, :, :-1] = ids[1, :, 1:]
        _, self.ix, self.inv = np.unique(
            ids.ravel(), return_index=True, return_inverse=True
        )

    def solve(self, x, refresh):
        c, h = self.c, self.h
        s = lattice(x, h.surface, c)
        self.grid[:, 0] = s.edge
        self.w = wake(self.grid, h.release, len(h.release), c) if refresh else self.w
        near = wake(self.grid[:, :2], h.release[-1:], 1, c)
        b = list(s.corners[[-1, 0, 1, 2]])
        cp = s.points[4]
        n = len(cp)
        counts = np.zeros(3, np.int64)
        tensor = aero.expanded_velocities_from_ring_vortices(
            cp, *b, np.ones(n), self.rb, counts, None, c.nu
        )
        s.matrix = np.einsum("ijk,ik->ij", tensor, s.normal)
        p = np.vstack([cp, s.points[:4].reshape(-1, 3)[self.ix]])
        if refresh or self.cache is None:
            self.cache = batch(p, self.v, self.threads)
            self.full += 1
        w, g, r, t = near
        induced = aero.collapsed_velocities_from_ring_vortices
        u = (
            self.cache
            + batch(p, self.young, self.threads)
            + induced(p, *w, g, r, counts, t, c.nu)
            + c.flow
        )
        move = (s.points - h.points) / c.dt
        rhs = np.sum((move[4] - u[:n]) * s.normal, 1)
        s.gamma = np.linalg.solve(s.matrix, rhs)
        u += induced(p, *b, s.gamma, self.rb, counts, None, c.nu)
        if counts.any():
            raise ArithmeticError(counts)
        v = u[n:][self.inv].reshape(4, n, 3) - move[:4]
        e = effective(s.gamma, h.gamma, c)
        f = c.rho * e[:, :, None] * np.cross(v, s.legs)
        df = s.gamma - h.gamma
        us = -c.rho * (df * s.area)[:, None] * s.normal / c.dt
        s.F = np.concatenate([f, us[None]]).transpose(1, 0, 2)
        s.release = s.gamma.reshape(2, c.nc, c.ns)[:, -1]
        finite(s.F, s.gamma, u, move)
        if refresh:
            _, meta = pack(near, c)
            self.diag["wakeMin"] = min(self.diag["wakeMin"], meta["wakeMin"])
            self.diag["coreMin"] = meta["coreMin"]
            residual = peak(np.sum((u[:n] - move[4]) * s.normal, 1))
            rel = residual / max(norm(c.flow), norm(move[4]).max())
            check(rel, 1e-8)
            check(e[3].reshape(2, c.nc, c.ns)[:, -1] - df.reshape(2, c.nc, c.ns)[:, -1])
            s.diag = dict(
                self.diag,
                normalAbs=residual,
                normalRel=rel,
                minSegment=norm(s.legs).min(),
                minArea=s.area.min(),
                nativePower=(move.transpose(1, 0, 2) * s.F).sum(),
            )
        return s

    def audit(self, s):
        c = self.c
        p, g, r, t = self.w
        check(g.reshape(2, -1, c.ns) - self.h.release[::-1].transpose(1, 0, 2), 0)
        check(
            t.reshape(2, -1, c.ns)
            - np.arange(1, len(self.h.release) + 1)[None, :, None] * c.dt
        )
        check(self.grid[0] * [1, -1, 1] - self.grid[1, :, ::-1])
        b = list(s.corners[[-1, 0, 1, 2]])
        near, dist = proximity(s.points, b, p, c.ns)
        if dist < 1e-12:
            raise ArithmeticError(("singular", dist))
        f = s.F.sum((0, 1))
        m = np.cross(s.points.transpose(1, 0, 2), s.F).sum((0, 1))
        scale = norm(s.F).sum()
        err = max(
            mirror(s.gamma, c) / peak(s.gamma),
            abs(f[1]) / scale,
            peak(m[[0, 2]]) / (scale * norm(s.points).max()),
        )
        check(err, 1e-7)
        s.diag.update(
            near=near,
            clearanceCap=dist,
            mirror=err,
            condition=np.linalg.cond(s.matrix),
            thrust=-f[0],
            Fz=f[2],
            My=m[1],
            unsteadyZ=s.F[:, 4, 2].sum(),
            unsteadyT=-s.F[:, 4, 0].sum(),
        )
