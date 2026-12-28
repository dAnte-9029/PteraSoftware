"""Prescribed hinge kinematics. SI and right-handed axes."""

import numpy as np


def ramp_state(elapsed, duration, amplitude):
    """Angle, speed and acceleration, including the two stationary intervals."""
    if duration <= 0 or not np.isfinite([elapsed, duration, amplitude]).all():
        raise ValueError("invalid ramp")
    s = min(1., max(0., elapsed / duration))
    return (
        amplitude * s**3 * (10 + s * (-15 + 6 * s)),
        amplitude * 30 * s**2 * (1 - s)**2 / duration,
        amplitude * 60 * s * (1 - s) * (1 - 2 * s) / duration**2,
    )


def hinged(points, chord, hinge, axis, angle, rate):
    """Rotate stations and chord together. Return position, chord and joint velocity."""
    axis = np.asarray(axis, float)
    length = np.linalg.norm(axis, axis=-1, keepdims=True)
    if not np.all(length > 0):
        raise ValueError("undefined hinge")
    unit = axis / length
    a = np.asarray(angle)[..., None]

    def turn(x):
        tangent = np.cross(unit, x)
        return x + np.sin(a) * tangent + (1 - np.cos(a)) * np.cross(unit, tangent)

    arm = turn(points - hinge)
    return hinge + arm, turn(chord), np.asarray(rate)[..., None] * np.cross(unit, arm)
