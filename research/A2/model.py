"""Spatial frame and tension field. Coordinates are span, aft, down."""

import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
import frame2
from layout import mesh

sys.path.append(str(Path(__file__).resolve().parents[1] / "A1"))
from fem import gradients, section


def exp(t):
    return Rotation.from_rotvec(t).as_matrix()


def log(r):
    return Rotation.from_matrix(r).as_rotvec()


def ry(t):
    return exp([0, t, 0])


def skew(a):
    x, y, z = a.T
    o = x * 0
    return np.stack([o, -z, y, z, o, -x, -y, x, o], axis=1).reshape(-1, 3, 3)


class Wing:
    def __init__(self, c, h=0.075, skin=False, fixed=False):
        self.c = c
        self.skin = skin
        self.fixed = fixed
        x, t, rods, roots, joints = mesh(c, h)
        n = len(x)
        self.n = n
        self.X = np.c_[x, np.zeros(n)]
        self.tr = t
        self.rods = rods
        self.roots = roots
        self.joints = joints
        e = self.e = np.vstack(rods)
        self.group = group = np.repeat(np.arange(len(rods)), list(map(len, rods)))
        self.area, g = gradients(x, t)
        self.B = np.c_[self.area, g.reshape(-1, 6)]
        d = self.X[e[:, 1]] - self.X[e[:, 0]]
        l = np.linalg.norm(d, axis=1)
        A, I = np.array([section(c["section"][min(2, i)]) for i in group]).T
        self.props = np.c_[l, A * c["E"], I * c["E"], 2 * I * c["G"], d / l[:, None]]
        m = np.zeros(n)
        j = np.zeros(n)
        self.parts = {}

        def add(name, idx, ma):
            a = np.zeros(n)
            np.add.at(a, idx, ma)
            m[:] += a
            self.parts[name] = a

        for label, mask in [
            ("spar", group == 0),
            ("brace", group == 1),
            ("ribs", group >= 2),
        ]:
            add(label, e[mask], (A * l * c["rho"])[mask, None] / 2)
        add("tape", e, l[:, None] * c["tape"] / 2)
        add("glue", joints, c["joint"])
        add("front", roots[0], c["front"])
        add("ball", roots[1], c["ball"])
        nodes = np.unique(e)
        adj = None if skin else nodes[cdist(x, x[nodes]).argmin(1)]
        add("cloth", t if skin else adj[t], self.area[:, None] * c["cloth"] / 3)
        np.add.at(j, e, (I * l * c["rho"] * 4 / 3)[:, None] / 2)
        j[roots] += np.array(
            [c["front"] * c.get("front_r2", 4e-5), c["ball"] * c.get("ball_r2", 6e-6)]
        )
        self.m = m
        self.j = j
        self.M = np.repeat(np.stack([m, j], 1), 3, axis=1)
        self.free = self.M > 0
        self.free[roots] = False
        if not fixed:
            self.free[roots[1], [1, 4]] = True
        self.p = np.flatnonzero(self.free)
        le = np.unique(rods[0])
        le = le[x[le, 0].argsort()]
        # Bond first row to the leading-edge rotation with a finite slope penalty.
        near = np.setdiff1d(np.unique(t[np.isin(t, le).sum(1) == 2]), le)
        i = np.searchsorted(x[le, 0], x[near, 0]).clip(1, len(le) - 1)
        a, b = le[i - 1], le[i]
        q = (x[near, 0] - x[a, 0]) / (x[b, 0] - x[a, 0])
        self.tie = (a, b, near, q, x[near, 1])
        self.ed = (6 * e[:, :, None] + np.arange(6)).reshape(-1, 12)
        self.td = (6 * t[:, :, None] + np.arange(3)).reshape(-1, 9)
        self.ld = np.c_[
            6 * a[:, None] + np.arange(6),
            6 * b[:, None] + np.arange(6),
            6 * near[:, None] + np.arange(3),
        ]
        if skin and c.get("D", 0) > 0:
            from bending import curvature

            self.curvature = curvature(self.X, self.tr, self.B, c["D"])
            self.kbend = sp.kron(
                self.curvature, sp.diags([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), format="csr"
            )
        self.reset()

    def reset(self):
        self.x = self.X.copy()
        self.r = np.tile(np.eye(3), (self.n, 1, 1))
        self.vel = np.zeros((self.n, 6))
        self.prev = self.vel.copy()
        self.delta = self.vel.copy()
        self.time = 0.0
        self.angle = 0.0

    def save(self):
        return {
            k: np.copy(getattr(self, k))
            for k in ("x", "r", "vel", "prev", "delta", "time", "angle")
        }

    def restore(self, state):
        for k, v in state.items():
            setattr(self, k, float(v) if np.ndim(v) == 0 else np.copy(v))

    def bond(self, x, r):
        a, b, j, u, h = self.tie
        s = (1 - u)[:, None]
        f = u[:, None]
        d = x[j] - s * x[a] - f * x[b]
        v = s * r[a, :, 2]
        w = f * r[b, :, 2]
        z = v + w
        k = self.c["bond"] / h**2
        dot = lambda a, b: np.sum(a * b, axis=1)
        l = dot(d, z)
        g = np.c_[-s * z, np.cross(v, d), -f * z, np.cross(w, d), z]
        K = g[:, :, None] * g[:, None, :]
        for m, y in [(3, v), (9, w)]:
            for p, t in [(0, -s), (6, -f), (12, np.ones_like(f))]:
                H = -skew(y) * (t[:, 0] * l)[:, None, None]
                K[:, p : p + 3, m : m + 3] += H
                K[:, m : m + 3, p : p + 3] += H.transpose(0, 2, 1)
            Y = y[:, :, None] * d[:, None, :]
            K[:, m : m + 3, m : m + 3] += l[:, None, None] * (
                0.5 * (Y + Y.transpose(0, 2, 1)) - dot(y, d)[:, None, None] * np.eye(3)
            )
        return g * (k * l)[:, None], K * k[:, None, None], 0.5 * k @ l**2

    def system(self, x, r, dt=0.0, tension=None):
        G, H, b = frame2.beam(
            x,
            r.reshape(-1, 3),
            self.x,
            self.r.reshape(-1, 3),
            self.e,
            self.props,
            self.c["tau"] / dt if dt else 0.0,
        )
        blocks = [(self.ed, G, H)]
        U = b[:, 0].sum()
        film = None
        Um = 0.0
        Ub = 0.0
        if self.skin:
            G, H, film = frame2.film(
                x,
                self.tr,
                self.B,
                self.c["C"],
                self.c["T"] if tension is None else tension,
            )
            blocks.append((self.td, G, H))
            Um = film[:, 0].sum()
            G, H, Ub = self.bond(x, r)
            blocks.append((self.ld, G, H))
        n = 6 * self.n
        g = sum(
            np.bincount(d.ravel(), z.ravel(), minlength=n) for d, z, _ in blocks
        ).reshape(-1, 6)
        if not hasattr(self, "pattern"):
            self.pattern = tuple(
                np.concatenate(
                    [
                        np.broadcast_to(arr, (len(d), d.shape[1], d.shape[1])).ravel()
                        for d, _, _ in blocks
                        for arr in [d[:, :, None] if i == 0 else d[:, None, :]]
                    ]
                ).astype(np.int32)
                for i in range(2)
            )
        K = sp.coo_matrix(
            (np.concatenate([h.ravel() for _, _, h in blocks]), self.pattern),
            shape=(n, n),
        ).tocsr()
        if hasattr(self, "curvature"):
            force = self.curvature @ x
            g[:, :3] += force
            K += self.kbend
            Um += 0.5 * np.sum(x * force)
        return (
            g,
            K,
            dict(
                beam=b,
                film=film,
                U=U + Um + Ub,
                mem=Um,
                bond=Ub,
                loss=b[:, 1].sum(),
                end=blocks[0][1],
            ),
        )

    def equilibrate(self):
        if not self.skin:
            return 0.0
        active = self.free.copy()
        active[:, [2, 3, 4]] = False
        p = np.flatnonzero(active)
        for it in range(80):
            g, K, o = self.system(self.x, self.r)
            err = abs(g[self.free]).max()
            if err < 1e-8:
                return err
            y = np.zeros_like(g)
            y[active] = spsolve(
                K[p][:, p] + sp.eye(len(p)) * max(1e-7, err * 0.01), -g[active]
            )
            for k in range(20):
                x = self.x + y[:, :3]
                r = exp(y[:, 3:]) @ self.r
                if self.system(x, r)[2]["U"] <= o["U"] + 1e-14:
                    break
                y *= 0.5
            self.x = x
            self.r = r
        raise RuntimeError(("prestress", err))

    def modes(self, dt=0):
        from scipy.sparse.linalg import eigsh

        g, K, o = self.system(self.x, self.r)
        lam, phi = eigsh(
            K[self.p][:, self.p],
            k=10,
            M=sp.diags(self.M[self.free]),
            sigma=-1.0,
            v0=np.random.default_rng(7).normal(size=len(self.p)),
        )
        return np.sign(lam) * np.sqrt(abs(lam)) / (2 * np.pi), phi

    def step(self, dt, beta, load=None, body=None, tol=2e-7):
        # Constant dt BDF2, left-spatial angular increments; state starts at rest.
        R, P = (np.eye(3), np.zeros(3)) if body is None else body
        F = np.zeros_like(self.vel)
        if load is not None:
            if load.shape not in ((self.n, 3), (self.n, 6)):
                raise ValueError("expected nodal forces or wrenches")
            F[:, : load.shape[1]] = load
        d = self.vel * dt
        a, b = self.roots
        x = self.x + d[:, :3]
        r = exp(d[:, 3:]) @ self.r
        x[a] = P
        r[a] = R @ ry(beta)
        slide = (x[b] - P) @ R[:, 1]
        phi = self.angle + d[b, 3:] @ R[:, 1]
        if self.fixed:
            slide = self.c["rear"]
            phi = beta
        p = self.p
        if body is not None:
            T = sp.kron(sp.eye(self.n * 2), R, format="csr")[:, p]
        for it in range(32):
            x[b] = P + slide * R[:, 1]
            r[b] = R @ ry(phi)
            delta = np.c_[x - self.x, log(r @ self.r.transpose(0, 2, 1))]
            v = (1.5 * delta - 0.5 * self.delta) / dt
            acc = (1.5 * v - 2 * self.vel + 0.5 * self.prev) / dt
            g, K, o = self.system(x, r, dt)
            res = g + self.M * acc - F
            f = res[self.free] if body is None else T.T @ res.ravel()
            err = np.max(abs(f))
            if err < tol:
                break
            K = K + sp.diags(self.M.ravel() * (1.5 / dt) ** 2)
            k = K[p][:, p] if body is None else T.T @ K @ T
            z = spsolve(k, -f)
            y = np.zeros_like(res)
            if body is None:
                y[self.free] = z
            else:
                y[:] = (T @ z).reshape(-1, 6)
            if not np.isfinite(y).all():
                raise RuntimeError("nonfinite")
            y /= max(1.0, np.max(abs(y[:, 3:])) / 0.4)
            x += y[:, :3]
            r = exp(y[:, 3:]) @ r
            slide += y[b, :3] @ R[:, 1]
            phi += y[b, 3:] @ R[:, 1]
        else:
            raise RuntimeError(("Newton", self.time, err))
        self.x = x
        self.r = r
        self.prev = self.vel
        self.vel = v
        self.delta = delta
        self.time += dt
        self.angle = phi
        o.update(
            energy=0.5 * np.sum(self.M * v * v),
            iter=it,
            err=err,
            root=res[self.roots],
            acc=acc,
            slide=slide - self.c["rear"],
            phi=phi,
            beta=beta,
        )
        return o
