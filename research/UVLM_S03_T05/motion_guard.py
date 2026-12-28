"""Audit equal-step BDF2 poses with inertial translation and body rates."""

import numpy as np
from scipy.spatial.transform import Rotation


def audit_motion(old, now, end, step):
    """Return signed endpoint trapezoid defects in metres and radians.

    The caller validates input shapes, proper orientations and finite data.
    Assumes resolved principal rotations and an already checked prior layer.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("invalid step")
    times = [u.time for u in (old, now, end)]
    if not np.all(np.abs(np.diff(times) - step) <= 1e-10):
        raise ValueError("clock")

    def increment(a, b):
        turn = Rotation.from_matrix(a.R.T @ b.R).as_rotvec()
        return np.r_[b.origin - a.origin, turn]

    rates = np.array([np.r_[u.velocity, u.omega] for u in (old, now, end)])
    if np.max(np.linalg.norm(rates[:, 3:], axis=1)) * step >= np.pi:
        raise ValueError("unresolved rotation")
    prior, current = increment(old, now), increment(now, end)
    change = np.diff(rates, axis=0)
    derivative = np.r_[end.acceleration, end.alpha]
    if not np.all(abs(3 * change[1] - change[0] - 2 * step * derivative) <= 1e-10):
        raise ValueError("inconsistent rate history")
    trap = step * (rates[1:] + rates[:-1]) / 2
    shadow = current - trap[1]
    # The previous quadrature error decays by 1/3. Local forcing depends
    # on curvature of the sampled rates, including at a change of forcing.
    memory = (prior - trap[0]) / 3
    curvature = step * (change[1] - change[0]) / 6
    if not np.all(abs(shadow - memory - curvature) <= 1e-10):
        raise ValueError("pose jump")
    # Independent integral enclosure for a local rate envelope.
    # Use the larger adjacent rate change at reversals around the
    # trapezoid. Retain the original absolute allowance outside this range.
    if not np.all(abs(shadow) <= 1e-5 + step * np.max(abs(change), axis=0) / 2):
        raise ValueError("unresolved endpoint motion")
    return shadow
