"""Ptera right/front/left/back/CP stencils in Ptera panel order."""

import numpy as np


def stencil(H, ns, first=False):
    a = H.reshape(-1, ns + 1, H.shape[-1])
    q = 0.75 * a[:-1] + 0.25 * a[1:]
    c = 0.25 * a[:-1] + 0.75 * a[1:]
    v = np.concatenate([q, a[-1:]])
    lag = np.zeros_like(v)
    if not first:
        lag[-1] = 0.25 * a[-1]
    flow = np.zeros((*v.shape[:2], 1))
    flow[-1] = 0.25

    def centers(b, cp):
        return np.stack(
            [
                (b[1:, 1:] + b[:-1, 1:]) / 2,
                (b[:-1, :-1] + b[:-1, 1:]) / 2,
                (b[:-1, :-1] + b[1:, :-1]) / 2,
                (b[1:, :-1] + b[1:, 1:]) / 2,
                (cp[:, :-1] + cp[:, 1:]) / 2,
            ],
            2,
        ).reshape(-1, b.shape[-1])

    return centers(v - lag, c), centers(lag, np.zeros_like(c)), centers(flow, flow[:-1])


def pull(maps, F):
    """Exact history adjoint. Third output is conjugate to dt*freestream."""
    return tuple(a.T @ F.reshape(-1, 3) for a in maps)


def instantaneous(maps, F, x, old, wind_step):
    """Frozen spatial offset in a rotating carrier. Return forces, couple and drift weights."""
    A, B, G = maps
    force, lag, flow = pull(maps, F)
    couple = np.cross(old - x, lag).sum(0) + np.cross(wind_step, flow[0])
    return force + lag, couple, lag, flow[0]


def work(load, v, w, x, old, vold, dwind, wind_step):
    force, couple, lag, flow = load
    drift = ((vold - v - np.cross(w, old - x)) * lag).sum() + flow @ (
        dwind - np.cross(w, wind_step)
    )
    return (v * force).sum() + couple @ w + drift


def extend_corner(H, X, W):
    """Continue from three material anchors into a free triangular corner.
    W rows locate (0,b), (a,b), (a,y). No interpolation of state in time.
    """
    (r, b, _), (a, t, _), (s, y, _) = W @ X
    if not np.allclose([r, t, s], [0, b, a], atol=1e-10, rtol=0) or min(a, y - b) <= 0:
        raise ValueError("invalid support triangle")
    result = H.copy()
    for i, (u, v, _) in enumerate(H @ X):
        if u < a - 1e-7 and v > b:
            result[i] = (
                np.array([1 - u / a, u / a - (v - b) / (y - b), (v - b) / (y - b)]) @ W
            )
    np.testing.assert_allclose(result @ X, H @ X, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.sum(1), 1, atol=1e-10, rtol=0)
    return result
