"""Time-resolved wrench diagnostics. Use right-handed coordinates throughout."""

import numpy as np


def shift(wrench, old_minus_new):
    """Move a wrench without changing the components' basis."""
    force, moment = np.split(np.asarray(wrench), 2, axis=-1)
    return np.concatenate((force, moment + np.cross(old_minus_new, force)), axis=-1)


def integrate(t, values, right=False):
    """Return impulse and time mean for sampled scalars or arrays."""
    dt = np.diff(np.asarray(t, dtype=float))
    x = np.asarray(values, dtype=float)
    if not len(dt) or len(x) != len(t) or not np.all(dt > 0):
        raise ValueError("expected matching samples on an increasing clock")
    samples = x[1:] if right else (x[1:] + x[:-1]) / 2
    impulse = np.tensordot(dt, samples, axes=1)
    return impulse, impulse / dt.sum()


def nearest_line(force, moment, floor):
    """Closest point satisfying dot(force, point) = moment constraint."""
    f = np.asarray(force, dtype=float)
    size = np.sum(f**2, axis=-1)
    ratio = np.divide(moment, size, out=np.full_like(size, np.nan),
                      where=(size > 0) & (size >= floor**2))
    return f * ratio[..., None]


def interactions(samples):
    """Factorial contrasts keyed by bit mask, including the baseline at zero."""
    n = len(samples)
    if n == 0 or n & (n - 1):
        raise ValueError("expected a complete binary design")
    terms = np.array(samples, dtype=float)
    for bit in range(n.bit_length() - 1):
        for mask in range(n):
            if mask & (1 << bit):
                terms[mask] -= terms[mask ^ (1 << bit)]
    return terms
