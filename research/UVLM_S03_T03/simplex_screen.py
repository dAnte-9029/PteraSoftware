"""Bound normalized residuals on a simplex with a shared linear control."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np
from scipy.optimize import linprog


@dataclass
class Screen:
    lower: float
    upper: float
    fraction: float
    weights: np.ndarray
    residual: np.ndarray


def screen(left, right, scale, reference=None, *, tol=1e-7, budget=4096):
    """Minimize max((abs(residual) - allowance) / scale).

    Supply two equal vertex-by-component arrays. At control fraction t
    each vertex follows its own segment with the same t. The allowance
    is zero by default or abs(reference) for strict improvement (negative
    optimum). The returned upper bound uses attainable weights. The lower
    bound relaxes each remaining interval to its endpoint convex hull.
    Bounds are numerical, subject to LP tolerances and floating point error.
    """
    a, b, s = (np.asarray(x, dtype=float) for x in (left, right, scale))
    offset = np.zeros_like(s) if reference is None else np.abs(reference)
    if (a.ndim != 2 or not a.size or b.shape != a.shape
            or s.shape != a.shape[1:] or offset.shape != s.shape
            or not all(np.isfinite(x).all() for x in (a, b, s, offset))
            or np.any(s <= 0) or not np.isfinite(tol) or tol <= 0):
        raise ValueError("invalid segments, reference, scale or tolerance")

    def solve(rows):
        n = len(rows)
        lhs = np.vstack([rows.T / s[:, None], -rows.T / s[:, None]])
        result = linprog(
            np.r_[np.zeros(n), 1.0],
            A_ub=np.column_stack((lhs, -np.ones(len(lhs)))),
            b_ub=np.tile(offset / s, 2),
            A_eq=[np.r_[np.ones(n), 0]], b_eq=[1],
            bounds=[(0, None)] * n + [(None, None)],
            options=dict(primal_feasibility_tolerance=1e-9,
                         dual_feasibility_tolerance=1e-9),
        )
        if not result.success:
            raise ArithmeticError(result.message)
        w = np.maximum(0, result.x[:-1])
        return result.fun, w / w.sum()

    def at(t):
        return (1 - t) * a + t * b

    def sample(t):
        rows = at(t)
        _, w = solve(rows)
        r = w @ rows
        return float(np.max((abs(r) - offset) / s)), t, w, r

    def interval(lo, hi):
        value, _ = solve(np.vstack([at(lo), at(hi)]))
        return value, lo, hi

    best = min(sample(0.), sample(1.), key=lambda x: x[0])
    queue = [interval(0., 1.)]
    for _ in range(budget):
        lower, lo, hi = heappop(queue)
        if best[0] - lower <= tol:
            return Screen(min(lower, best[0]), *best)
        mid = (lo + hi) / 2
        best = min(best, sample(mid), key=lambda x: x[0])
        heappush(queue, interval(lo, mid))
        heappush(queue, interval(mid, hi))
    raise ArithmeticError("subdivision budget exhausted")
