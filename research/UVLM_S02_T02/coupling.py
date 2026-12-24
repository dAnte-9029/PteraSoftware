"""Current material wrench, BDF2 and an approximate coupled Newton tangent."""

import numpy as np
from scipy import sparse
from model import exp, log, ry
from transfer import stencil
from fluid import check, norm, peak, finite, Flow


class Port:
    def __init__(self, c, z):
        self.c = c
        self.H = z["H"]
        self.T = z["rowToG"]
        self.origin = z["originG"]
        self.faces = z["faces"]
        self.maps = []
        for j, order in enumerate(z["order"]):
            maps = stencil(self.H[order], c.ns)
            for key, m in zip("ABG", maps):
                check(m - z[key + str(j) + "0"])
            self.maps.append(maps)
        self.facesTE = self.faces[-c.ns :]
        self.weights = self.H[self.facesTE]
        self.cp = self.maps[0][0][4::5]

    def surface(self, x):
        g = (self.H @ x).reshape(-1, self.c.ns + 1, 3)
        return (
            np.stack(
                [g.reshape(-1, 3) @ self.T[0], g[:, ::-1].reshape(-1, 3) @ self.T[1]]
            )
            + self.origin[:, None]
        )

    def wrench(self, x, s, audit=False):
        # Transport each current force from its actual vortex point to its
        # current material anchor. Resolve each TE panel's free couple locally.
        c = self.c
        n = c.nc * c.ns
        a, b, _ = self.maps[0]
        f = s.F[:n].reshape(-1, 3) @ self.T[0].T
        J = a + b
        base = J.T @ f
        p = (
            s.points[:, :n].transpose(1, 0, 2).reshape(-1, 3) - self.origin[0]
        ) @ self.T[0].T
        offset = p - J @ x
        moment = (
            np.cross(offset[-5 * c.ns :], f[-5 * c.ns :]).reshape(c.ns, 5, 3).sum(1)
        )
        v = self.weights @ x
        d = v - v.mean(1, keepdims=True)
        tensor = (
            np.eye(3) * (d * d).sum((1, 2))[:, None, None] - d.transpose(0, 2, 1) @ d
        )
        alpha = np.linalg.solve(tensor, moment[..., None])
        extra = np.cross(alpha.transpose(0, 2, 1), d)
        corr = self.weights.reshape(-1, len(x)).T @ extra.reshape(-1, 3)
        load = base + corr
        if audit:
            scale = norm(f).sum()
            err = max(
                peak(load.sum(0) - f.sum(0)) / scale,
                peak(np.cross(x, load).sum(0) - np.cross(p, f).sum(0))
                / (scale * norm(p).max()),
            )
            check(err, 1e-9)
            s.diag.update(
                wrench=err, couple=norm(moment.sum(0)), extraMax=norm(corr).max()
            )
            s.corr = corr
            s.panelMoment = moment
            s.arm = d
        return load

    def powers(self, s, x, old, v, vo):
        c = self.c
        power = lag = 0.0
        for j, (a, b, g) in enumerate(self.maps):
            sl = slice(j * c.nc * c.ns, (j + 1) * c.nc * c.ns)
            f = s.F[sl].reshape(-1, 3) @ self.T[j].T
            points = (
                (a @ x + b @ old) @ self.T[j] + self.origin[j] + g * (c.dt * c.flow)
            )
            check(points - s.points[:, sl].transpose(1, 0, 2).reshape(-1, 3))
            power += ((a @ v + b @ vo) * f).sum()
            lag += ((a.T @ f) * v + (b.T @ f) * vo).sum()
            if j == 0:
                drift = ((b @ (vo - v)) * f).sum()
                carrier = (v * s.corr).sum()
                actual = (v * s.load).sum()
                d = s.arm
                t = (
                    np.eye(3) * (d * d).sum((1, 2))[:, None, None]
                    - d.transpose(0, 2, 1) @ d
                )
                w = np.linalg.solve(t, np.cross(d, self.weights @ v).sum(1)[..., None])
                err = peak(
                    [
                        power - actual - drift + carrier,
                        carrier - (w[..., 0] * s.panelMoment).sum(),
                    ]
                )
                den = max(1.0, norm(f).sum() * norm(v).max())
                check(err / den, 1e-9)
                s.diag.update(
                    material=actual,
                    historyPower=drift,
                    couplePower=carrier,
                    workError=err / den,
                )
        check((power - lag) / max(1.0, abs(power)), 1e-9)
        s.diag.update(power=power)


def tangent(w, port, s, K):
    """Eliminate the symmetric CP circulation increment for the preconditioner."""
    c = port.c
    n = c.nc * c.ns
    normal = s.normal[:n] @ port.T[0].T
    B = np.zeros((n, w.n, 6))
    B[:, :, :3] = port.cp[:, :, None] * normal[:, None, :]
    B = B[:, w.free]
    A = s.matrix[:n, :n] + s.matrix[:n, n:].reshape(n, c.nc, c.ns)[:, :, ::-1].reshape(
        n, n
    )
    # dGamma = A^-1 B dx / dt. This is a derivative only.
    matrix = K[w.p][:, w.p].toarray()
    matrix += c.rho / c.dt**2 * (B.T * s.area[:n]) @ np.linalg.solve(A, B)
    return matrix


def advance(w, port, h, beta, feedback=True, tol=1e-7, limit=36):
    c = port.c
    dt = c.dt
    flow = Flow(c, h)
    trace = []
    if not feedback:
        o = w.step(dt, beta)
        s = flow.solve(port.surface(w.x), True)
        trace.append([o["err"], 1, 0])
    else:
        a, b = w.roots
        d = w.vel * dt
        x = w.x + d[:, :3]
        r = exp(d[:, 3:]) @ w.r
        x[a] = 0
        r[a] = ry(beta)
        phi = w.angle + d[b, 4]
        x[b, [0, 2]] = 0
        refresh = True
        previous = None
        for it in range(limit):
            r[b] = ry(phi)
            delta = np.c_[x - w.x, log(r @ w.r.transpose(0, 2, 1))]
            v = (1.5 * delta - 0.5 * w.delta) / dt
            acc = (1.5 * v - 2 * w.vel + 0.5 * w.prev) / dt
            g, K, o = w.system(x, r, dt)
            s = flow.solve(port.surface(x), refresh)
            load = port.wrench(x, s)
            res = g + w.M * acc
            res[:, :3] -= load
            err = peak(res[w.free])
            finite(res, s.F, v, r, x, o["U"], o["loss"], o["film"])
            trace.append(
                [
                    err,
                    int(refresh),
                    peak(load - previous) if previous is not None else 0.0,
                ]
            )
            previous = load
            if err < tol and refresh:
                w.x, w.r, w.prev, w.vel, w.angle, w.delta = x, r, w.vel, v, phi, delta
                w.time += dt
                o.update(
                    energy=0.5 * np.sum(w.M * v * v),
                    iter=it,
                    err=err,
                    root=res[w.roots],
                    acc=acc,
                    slide=x[b, 1] - w.c["rear"],
                    phi=phi,
                    beta=beta,
                )
                break
            refresh = it == 4 or err < 2 * tol
            K += sparse.diags(w.M.ravel() * (1.5 / dt) ** 2)
            matrix = tangent(w, port, s, K)
            dy = np.zeros_like(v)
            dy[w.free] = np.linalg.solve(matrix, -res[w.free])
            finite(dy)
            x += dy[:, :3]
            r = exp(dy[:, 3:]) @ r
            phi += dy[b, 4]
        else:
            raise RuntimeError(("coupled Newton", trace))
    flow.audit(s)
    s.load = port.wrench(w.x, s, True)
    port.powers(s, w.x, h.x, w.vel[:, :3], h.vel[:, :3])
    s.diag.update(nFull=flow.full, residual=o["err"], iterations=len(trace))
    return flow, s, o, np.array(trace)
