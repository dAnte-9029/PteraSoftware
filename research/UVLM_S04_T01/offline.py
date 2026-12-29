"""Pure reductions on time series. Times increase, phases are unwrapped turns."""

import numpy as np
from scipy.integrate import trapezoid


def shift(moment, force, displacement):
    """Move moment to a new point given new minus old in a right-handed basis."""
    return np.asarray(moment) - np.cross(displacement, force)


def split_rate(times, difference, initial):
    """Contributions from initial offset, accumulated offset and local evolution."""
    duration = times[-1] - times[0]
    return np.array([duration * initial, duration * (difference[0] - initial),
                     trapezoid(difference - difference[0], times)])


def sectors(times, turns, values, start, count):
    """Integrate linear samples within equal cyclic sectors on supplied support."""
    if count < 1 or np.any(np.diff(turns) <= 0) or np.any(np.diff(times) <= 0):
        raise ValueError("invalid sectors or non-increasing samples")
    phase = (np.asarray(turns) - start) * count
    edges = np.arange(np.floor(phase[0]) + 1, phase[-1])
    grid = np.union1d(times, np.interp(edges, phase, times))
    bins = np.floor(np.interp((grid[1:] + grid[:-1]) / 2, times, phase)).astype(int)
    y = np.interp(grid, times, values)
    dt = np.diff(grid)
    return tuple(np.bincount(bins % count, weights=w, minlength=count)
                 for w in (dt, dt * (y[1:] + y[:-1]) / 2))


def harmonic(times, values, turns):
    """Time-weighted centered first complex coefficient."""
    duration = times[-1] - times[0]
    mean = trapezoid(values, times) / duration
    return 2 * trapezoid((values - mean) * np.exp(-2j * np.pi * turns), times) / duration


def available(publication, cut):
    return np.flatnonzero(np.asarray(publication) <= cut)


def disjoint(a, b):
    """Closed intervals described by (series, first, last)."""
    return a[0] != b[0] or a[2] < b[1] or b[2] < a[1]


def interval(x, delta, tolerance):
    """Bounds for strict absolute improvement by tolerance (negative allows loss).

    Caller handles open endpoints. Zero-width sets are discarded.
    """
    limit = abs(x) - tolerance
    if limit <= 0:
        return None
    if delta == 0:
        return (0., 1.) if abs(x) < limit else None
    a, b = sorted(((-limit - x) / delta, (limit - x) / delta))
    lo, hi = max(0., a), min(1., b)
    return (lo, hi) if lo < hi else None
