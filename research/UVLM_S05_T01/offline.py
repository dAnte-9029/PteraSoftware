"""Offline operators. Time in seconds, angles in radians."""
import numpy as np

integrate = np.trapezoid


def allowed(identity, aliases, protected, interval, denied):
    key = aliases[identity]
    return key not in protected and all(
        interval[1] < a or interval[0] > b for a, b in denied.get(key, [])
    )


def bracket(t, x, limits, available=None, cut=None):
    a, b = limits
    i, j = np.searchsorted(t, a, 'right') - 1, np.searchsorted(t, b)
    if i < 0 or j >= len(t) or a >= b or np.any(np.diff(t) <= 0):
        raise ValueError("missing support")
    s = slice(i, j+1)
    if cut is not None and max(t[j], np.max(available[s])) > cut:
        raise ValueError("future")
    if np.any(np.diff(x[s].astype(float)) < 0):
        raise ValueError("reversal")
    return s


def residual(u, x):
    return x - x[0] - u * (x[-1] - x[0])


def harmonic(t, phase, y, order=1):
    duration = t[-1] - t[0]
    centered = y - integrate(y, t) / duration
    return 2 * integrate(centered * np.exp(-1j*order*phase), t) / duration


def shape(t, q):
    duration = t[-1]-t[0]
    area = integrate(q, t)
    delta = q[-1]-q[0]
    return np.array([area, area-duration*q[0], delta,
                     area-duration*(q[0]+q[-1])/2])


def order_matrix(u, angles):
    columns = [u*(1-u)]
    for angle in angles:
        columns.extend(residual(u, f(angle)) for f in (np.cos, np.sin))
    matrix = np.array(columns).T
    norm = np.linalg.norm(matrix, axis=0)
    normalized = matrix / np.maximum(norm, 1e-14)
    _, spectrum, vectors = np.linalg.svd(normalized, full_matrices=True)
    weakest = spectrum[-1] if len(u) >= len(columns) else 0.
    return matrix, normalized.T@normalized, weakest, vectors[-1]


def moving_balance(t, arm, arm_rate, momentum, angular, force, moment):
    def change(x):
        return x[-1]-x[0]
    return (integrate(moment-np.cross(arm, force), t, axis=0)
            - change(angular) + change(np.cross(arm, momentum))
            - integrate(np.cross(arm_rate, momentum), t, axis=0))


def distance(left, right, width):
    """Exact minimax for finite joint scenarios with positive combined widths."""
    if np.any(np.asarray(width) <= 0):
        raise ValueError("unknown or nonpositive tolerances")
    return min(np.max(np.abs(a-b)/width) for a in left for b in right)
