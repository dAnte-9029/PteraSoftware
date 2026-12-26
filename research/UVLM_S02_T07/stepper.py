"""Two independently constrained wings on a prescribed base. SI, row vectors."""

from dataclasses import dataclass
from copy import copy, deepcopy
import numpy as np
from scipy import sparse
from model import exp, log, ry
from fluid import Flow, S, peak, check, finite, batch, pack
from screening import screen, invalid


@dataclass(frozen=True)
class Input:
    time: float
    origin: np.ndarray
    R: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    acceleration: np.ndarray
    alpha: np.ndarray
    wind: np.ndarray
    gravity: np.ndarray
    density: float
    phase: np.ndarray
    drive: np.ndarray

    def validate(self, previous, dt):
        for k, x in vars(self).items():
            shape = (
                (3, 3)
                if k == "R"
                else (
                    (2,)
                    if k in ("phase", "drive")
                    else () if k in ("density", "time") else (3,)
                )
            )
            if np.shape(x) != shape or not np.isfinite(x).all():
                raise ValueError(k)
        if self.density <= 0 or dt <= 0 or abs(self.time - previous.time - dt) > 1e-10:
            raise ValueError("clock or density")
        if peak(self.R.T @ self.R - np.eye(3)) > 1e-10 or np.linalg.det(self.R) < 0:
            raise ValueError("orientation")
        if (
            peak(self.phase - previous.phase) >= np.pi
            or peak(self.drive - previous.drive) >= np.pi
        ):
            raise ValueError("aliased input")
        # Reject discontinuities inconsistent with endpoint rates.
        dv = dt * (self.velocity + previous.velocity) / 2
        dr = dt * (self.omega + previous.omega) / 2
        if (
            peak(self.origin - previous.origin - dv) > 1e-5
            or peak(log(previous.R.T @ self.R) - dr) > 1e-5
        ):
            raise ValueError("pose discontinuity")


def shift(wrench, arm):
    """arm goes from old reference to new, in the wrench frame."""
    return np.concatenate(
        (wrench[..., :3], wrench[..., 3:] - np.cross(arm, wrench[..., :3])), axis=-1
    )


def wrench(x, f, m=0):
    return np.r_[f.sum(0), (np.cross(x, f) + m).sum(0)]


def transport(u, x, v, spin):
    """G components. v and spin are relative to the moving base."""
    cross = np.cross
    return (
        u.acceleration @ u.R
        + cross(u.alpha, x)
        + cross(u.omega, cross(u.omega, x) + 2 * v),
        u.alpha + cross(u.omega, spin),
    )


def to_body(f, T):
    return np.c_[f[:, :3] @ T, np.linalg.det(T) * f[:, 3:] @ T]


def ledger(w, p, j, u, x, v, acc, load, internal):
    T = p.T[j]
    r = x @ T + p.origin[j]
    vrel = to_body(v, T)
    a, h = transport(u, r, vrel[:, :3], vrel[:, 3:])
    inertial = to_body(acc, T) + np.c_[a, h]
    dynamic = w.M * inertial
    weight = w.M[:, :3] * (u.gravity @ u.R)
    external = load @ T
    residual = to_body(internal, T) + dynamic
    residual[:, :3] -= weight + external
    nodal = to_body(residual, T.T)
    support = to_body(np.where(w.free, 0, nodal), T)
    constraint = residual - support
    roots = np.stack(
        [-wrench(r[[i]], support[[i], :3], support[[i], 3:]) for i in w.roots]
    )
    aux = wrench(r, constraint[:, :3], constraint[:, 3:])
    ma = wrench(r, dynamic[:, :3], dynamic[:, 3:])
    aero = wrench(r, external)
    grav = wrench(r, weight)
    absolute = (
        vrel
        + np.c_[
            u.velocity @ u.R + np.cross(u.omega, r), np.broadcast_to(u.omega, r.shape)
        ]
    )
    mom = w.M * absolute
    momentum = wrench(r, mom[:, :3], mom[:, 3:])
    base = -roots.sum(0) @ np.r_[u.velocity @ u.R, u.omega]
    return nodal, dict(
        roots=roots,
        constraint=aux,
        inertia=ma,
        gravity=grav,
        aero=aero,
        momentum=momentum,
        kinetic=0.5 * np.sum(absolute * mom),
        drivePower=np.sum(support * vrel),
        constraintPower=np.sum(constraint * absolute),
        basePower=base,
        airPower=np.sum(external * absolute[:, :3]),
        weightPower=np.sum(weight * absolute[:, :3]),
        balance=aero + grav - roots.sum(0) + aux - ma,
    )


def material(p, j, u, s, x, audit):
    """Permute reflected panel and segment order only for load transfer."""
    n = p.c.nc * p.c.ns
    sl = slice(j * n, (j + 1) * n)
    f = s.F[sl] @ u.R
    pts = (s.points[:, sl].transpose(1, 0, 2) - u.origin) @ u.R
    if j:

        def order(a):
            return a.reshape(p.c.nc, p.c.ns, 5, 3)[:, ::-1][
                :, :, [2, 1, 0, 3, 4]
            ].reshape(n, 5, 3) * [1, -1, 1]

        f, pts = order(f), order(pts)
    return p.wrench(x, S(F=f, points=pts.transpose(1, 0, 2), diag={}), audit)


def matrix(w, p, j, u, s, K):
    # Block Jacobi preconditioner only. Residual uses the full paired solve.
    n = p.c.nc * p.c.ns
    ix = np.arange(n)
    if j:
        ix = n + ix.reshape(p.c.nc, p.c.ns)[:, ::-1].ravel()
    normal = s.normal[ix] @ u.R @ p.T[j].T
    B = np.zeros((n, w.n, 6))
    B[:, :, :3] = p.cp[:, :, None] * normal[:, None, :]
    B = B[:, w.free]
    A = s.matrix[np.ix_(ix, ix)]
    H = K[w.p][:, w.p].toarray()
    H.flat[:: len(H) + 1] += w.M[w.free] * (1.5 / p.c.dt) ** 2
    H += u.density / p.c.dt**2 * (B.T * s.area[ix]) @ np.linalg.solve(A, B)
    return H


class Stepper:
    """Loaded restart. No future samples or archive handles are required."""

    def __init__(self, port, body, wing, state, probes, shape=None, basis=None):
        self.port, self.body, self.wing = port, body, wing
        self.probes = np.array(probes, float, copy=True)
        self.shape, self.basis = shape, basis
        self.restore(state)

    def snapshot(self):
        return deepcopy(self.state)

    def restore(self, state):
        s = deepcopy(state)
        h = s.history
        if (
            len(s.wings) != 2
            or h.grid.shape[1] != len(h.release)
            or not len(h.release) > 2
        ):
            raise ValueError("incomplete history")
        finite(h.grid, h.release, h.gamma, h.surface, h.points)
        check(h.release[-1] - h.gamma.reshape(2, self.port.c.nc, self.port.c.ns)[:, -1])
        self.state = s

    def step(self, u):
        p = self.port
        c = copy(p.c)
        dt = c.dt
        u.validate(self.state.input, dt)
        c.flow = u.wind
        c.rho = u.density
        h = self.state.history
        flow = Flow(c, h)
        wings = [copy(self.wing) for _ in range(2)]
        trial = []
        for j, w in enumerate(wings):
            w.restore(self.state.wings[j])
            a, d = w.roots
            if self.shape is None:
                x = w.x + w.vel[:, :3] * dt
                r = exp(w.vel[:, 3:] * dt) @ w.r
                phi = w.angle + w.vel[d, 4] * dt
            else:
                x, r, phi = self.shape(j, u)
            x[a] = 0
            x[d, [0, 2]] = 0
            r[a] = ry(u.drive[j])
            trial.append(S(x=x, r=r, phi=phi))
        refresh = True
        for it in range(36):
            surf = (
                np.stack([p.surface(t.x)[j] for j, t in enumerate(trial)]) @ u.R.T
                + u.origin
            )
            s = flow.solve(surf, refresh)
            err = 0.0
            for j, (w, t) in enumerate(zip(wings, trial)):
                x, r = t.x, t.r
                r[w.roots[1]] = ry(t.phi)
                t.delta = np.c_[x - w.x, log(r @ w.r.transpose(0, 2, 1))]
                t.v = (1.5 * t.delta - 0.5 * w.delta) / dt
                t.acc = (1.5 * t.v - 2 * w.vel + 0.5 * w.prev) / dt
                internal, t.K, t.o = w.system(x, r, dt)
                load = material(p, j, u, s, x, refresh)
                t.res, t.out = ledger(w, p, j, u, x, t.v, t.acc, load, internal)
                finite(t.res, t.v, t.acc, t.o["U"], t.o["loss"])
                if self.shape is None:
                    err = max(err, peak(t.res[w.free]))
                elif self.basis is not None:
                    t.B = self.basis(j, u)
                    err = max(err, peak(t.B.T @ t.res[w.free]))
            if err < 1e-7 and refresh:
                break
            refresh = it == 4 or err < 2e-7
            for j, (w, t) in enumerate(zip(wings, trial)):
                H = matrix(w, p, j, u, s, t.K)
                f = t.res[w.free]
                dy = np.zeros_like(t.v)
                if self.basis is None:
                    dy[w.free] = np.linalg.solve(H, -f)
                else:
                    dy[w.free] = t.B @ np.linalg.solve(t.B.T @ H @ t.B, -t.B.T @ f)
                t.x += dy[:, :3]
                t.r = exp(dy[:, 3:]) @ t.r
                t.phi += dy[w.roots[1], 4]
        else:
            raise RuntimeError(("Newton", err))
        outputs = []
        for j, (w, t) in enumerate(zip(wings, trial)):
            prev = w.x
            w.x, w.r, w.prev, w.vel, w.angle, w.delta, w.time = (
                t.x,
                t.r,
                w.vel,
                t.v,
                t.phi,
                t.delta,
                u.time,
            )
            diag = screen(p, w, prev, self.body, t.o)
            if invalid(diag):
                raise ArithmeticError(("geometry", diag))
            sl = slice(j * c.nc * c.ns, (j + 1) * c.nc * c.ns)
            raw = wrench(
                (s.points[:, sl].transpose(1, 0, 2).reshape(-1, 3) - u.origin) @ u.R,
                s.F[sl].reshape(-1, 3) @ u.R,
            )
            check(raw - t.out["aero"], 1e-8)
            check(t.out["balance"], 1e-5)
            if self.shape is None:
                check(t.out["constraint"], 1e-5)
            t.out.update(
                U=t.o["U"],
                loss=t.o["loss"],
                clear=diag["clear"],
                short=diag["short"],
                x=t.x,
                r=t.r,
                vel=t.v,
                acc=t.acc,
                freePeak=peak(t.res[w.free]),
            )
            outputs.append(t.out)
        from inflow import bound

        xyz = self.probes @ u.R.T + u.origin

        def field(rings):
            return batch(xyz, pack(rings, c)[0], flow.threads)

        induced = (field(bound(s.corners, s.gamma, c)) + field(flow.w)) @ u.R
        finite(induced)
        next_h = S(
            grid=flow.grid,
            release=np.concatenate([h.release, s.release[None]]),
            gamma=s.gamma,
            points=s.points,
            surface=surf,
        )
        out = dict(
            wing={k: np.stack([o[k] for o in outputs]) for k in outputs[0]},
            induced=induced,
            residual=err,
            normal=s.diag["normalRel"],
            iterations=it + 1,
            valid=True,
            constrained=self.shape is not None,
        )
        self.state = S(
            input=deepcopy(u), history=next_h, wings=[w.save() for w in wings]
        )
        return out
