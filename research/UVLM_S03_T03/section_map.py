"""Material grid utilities. Use a single right-handed frame and SI units."""

import numpy as np


def resample(grid, count):
    """Interpolate uniform material coordinates on the penultimate axis."""
    x = np.asarray(grid)
    if x.ndim < 2:
        raise ValueError("missing span or component axis")
    n = x.shape[-2] - 1
    if n < 1 or count < 1:
        raise ValueError("empty span")
    u = np.linspace(0, n, count + 1)
    i = np.minimum(u.astype(int), n - 1)
    return x[..., i, :] + (u - i)[:, None] * (x[..., i + 1, :] - x[..., i, :])


def sections(grid, count):
    """Root-first right, left grids (...,2,chord,span,3) to positive FLU span.

    Chord nodes are uniform from leading to trailing edge. Apply the same
    linear map to position, velocity and acceleration separately. Returns
    quarter-line starts and ends, quarter and rear sample centers, and
    physical leading and trailing centers. No panels bridge the root gap.
    """
    x = resample(grid, count)
    if x.ndim < 4 or x.shape[-4] != 2 or x.shape[-3] < 2 or x.shape[-1] != 3:
        raise ValueError("expected two vector grids")
    x[..., 0, :, :, :] = x[..., 0, :, ::-1, :].copy()

    def line(fraction):
        u = fraction * (x.shape[-3] - 1)
        i = min(int(u), x.shape[-3] - 2)
        return x[..., i, :, :] + (u - i) * (x[..., i + 1, :, :] - x[..., i, :, :])

    def flatten(a):
        return a.reshape(*a.shape[:-3], -1, 3)

    def center(a):
        return flatten((a[..., 1:, :] + a[..., :-1, :]) / 2)

    q = line(0.25)
    return (flatten(q[..., :-1, :]), flatten(q[..., 1:, :]), center(q),
            center(line(0.75)), center(line(0)), center(line(1)))


def impulse_terms(gamma, area):
    """Per-interval product rule for oriented area, before density and sign."""
    g = np.asarray(gamma, dtype=float)[..., None]
    a = np.asarray(area, dtype=float)
    if g.ndim < 2 or len(g) < 2 or a.shape != g.shape[:-1] + (3,):
        raise ValueError("expected a time series of scalar and vector fields")
    size = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(g).all() or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("inconsistent or degenerate panels")
    normal = a / size
    return (np.diff(g * a, axis=0),
            -g[:-1] * normal[:-1] * np.diff(size, axis=0),
            -g[:-1] * size[1:] * np.diff(normal, axis=0))
