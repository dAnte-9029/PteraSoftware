"""Offline comparisons for time-aligned scalar signals."""

import numpy as np


def harmonic(time, signal, cycles):
    """Return time mean and first complex coefficient over one supplied interval.

    Cycles are unwrapped revolutions relative to a shared phase marker.
    The coefficient has peak amplitude for a uniformly rotating sinusoid.
    """
    t, y, phase = [np.asarray(x, float) for x in (time, signal, cycles)]
    if (
        t.ndim != 1
        or len(t) < 4
        or t.shape != y.shape
        or t.shape != phase.shape
        or not np.isfinite([t, y, phase]).all()
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(phase) < 0)
    ):
        raise ValueError("Expected finite ordered samples")
    dt = np.diff(t)
    weights = (np.r_[dt, 0] + np.r_[0, dt]) / (2 * dt.sum())
    mean = weights @ y
    return mean, 2 * weights @ ((y - mean) * np.exp(-2j * np.pi * phase))


def resolution(coarse, fine, *other_differences):
    """Compare signed estimates with absolute differences in the same units."""
    if not np.isfinite([coarse, fine, *other_differences]).all():
        raise ValueError("Incomplete comparison")
    scale = max(map(abs, (coarse - fine, *other_differences)))
    lower = min(abs(coarse), abs(fine))
    same = np.sign(coarse) == np.sign(fine)
    return scale, bool(same and lower > 3 * scale), bool(same and lower > 10 * scale)


def endpoint_defect(previous_increment, previous_rate, rate, step):
    """Return the BDF2 increment minus the trapezoidal increment.

    Use one frame and equal time steps. For body angular rates supply the
    previous rotation vector obtained from successive body orientations.
    Each increment must lie inside the principal rotation branch.
    """
    delta, old, new = [
        np.asarray(x, float) for x in (previous_increment, previous_rate, rate)
    ]
    if (
        delta.shape != old.shape
        or old.shape != new.shape
        or not np.isfinite([delta, old, new]).all()
        or not np.isfinite(step)
        or step <= 0
    ):
        raise ValueError("Invalid rate history or step")
    return (delta + 2 * step * new) / 3 - step * (old + new) / 2
