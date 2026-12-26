"""Causal prescribed-wake probes. SI units in the source lattice frame."""

import numpy as np
from fluid import batch, pack
from replay import wake


def bands(edge, release, k, c, cuts):
    """Yield complete closed rings, with absolute age even inside a subwindow."""
    lo = 0
    for end in (*cuts, np.inf):
        hi = min(end, k)
        if hi <= lo:
            yield None
            continue
        age = np.arange(lo, hi + 1)
        grid = edge[np.maximum(k - age, 1)].transpose(1, 0, 2, 3)
        grid = grid + age[None, :, None, None] * c.dt * c.flow
        p, g, r, t = wake(grid, release[k - hi : k - lo], hi - lo, c)
        yield p, g, r, t + lo * c.dt
        lo = hi


def bound(corners, gamma, c):
    radius = np.zeros((len(gamma), 4))
    radius.reshape(2, c.nc, c.ns, 4)[:, -1, :, 3] = 0.03 * c.chord
    return list(corners[[-1, 0, 1, 2]]), gamma, radius, np.zeros(len(gamma))


def evaluate(points, rings, c, scale=1.0):
    if rings is None:
        return np.zeros_like(points)
    v, _ = pack(rings, c)
    v[7] *= scale**2
    return batch(points, v, 1)


def observables(v, vertical, rho):
    """Downstream, right, up. Pressure uses full velocity."""
    x, y, z = np.moveaxis(v, -1, 0)
    speed = np.linalg.norm(v, axis=-1)
    angle = np.rad2deg(np.arctan2(np.where(vertical, y, z), x))
    return np.stack((x, y, z, speed, angle, 0.5 * rho * speed**2), axis=-1)


def periodic(table, cycles):
    """Table rows start at phase zero, cycles may be unwrapped."""
    u = np.asarray(cycles) % 1 * len(table)
    i = np.floor(u).astype(int)
    f = (u - i).reshape(u.shape + (1,) * (table.ndim - 1))
    return table[i % len(table)] * (1 - f) + table[(i + 1) % len(table)] * f


def metrics(x, area):
    """Time by station by channel. Equal time steps and positive station areas."""
    if x.ndim != 3 or x.shape[1] != len(area) or np.any(area <= 0):
        raise ValueError("check dimensions and integration weights")

    def avg(a):
        return np.average(a.mean(axis=0), axis=0, weights=area)

    bias = avg(x)
    return dict(
        mean=bias,
        rms=np.sqrt(avg(x * x)),
        wave=np.sqrt(avg((x - bias) ** 2)),
        low=x.min((0, 1)),
        high=x.max((0, 1)),
        peak=abs(x).max((0, 1)),
    )


def harmonic(x, cycles, n):
    """Complex amplitude for uniformly sampled full periods, cosine convention."""
    return 2 * np.tensordot(np.exp(-2j * np.pi * n * cycles), x, axes=(0, 0)) / len(x)


def window(t, start, end):
    return (t > start) & (t <= end)


def proxy(v, xyz, area, vertical, rho, limit):
    """Signed unit slope normal load and moment at the coordinate origin.

    Positive vertical-tail incidence acts toward the right. Horizontal
    incidence acts upward. Span velocity is excluded from dynamic pressure.
    """
    axis = 1 if vertical else 2
    x, w = v[..., 0], v[..., axis]
    angle = np.clip(np.arctan2(w, x), -limit, limit)
    pressure = 0.5 * rho * (x * x + w * w)
    force = np.zeros_like(v)
    force[..., axis] = pressure * angle * area
    return np.column_stack(
        (pressure @ area, force[..., axis].sum(1), np.cross(xyz, force).sum(1))
    )
