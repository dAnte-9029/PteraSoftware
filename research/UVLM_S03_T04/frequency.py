"""Prescribed shaft motion in seconds, Hz and unwrapped radians."""
from math import isfinite, tau


def shaft(t, duration, initial_hz, change_hz, phase0, direction=1):
    """Return phase, angular velocity and acceleration for a quintic ramp.

    Before zero and after duration the respective endpoint rates persist.
    Supply elapsed physical time, never the previously advanced phase.
    """
    if not all(map(isfinite, (t, duration, initial_hz, change_hz, phase0))):
        raise ValueError("finite inputs required")
    if duration <= 0 or direction not in (-1, 1):
        raise ValueError("invalid duration or rotation direction")
    u = min(1.0, max(0.0, t / duration))
    h = u**3 * (10 + u * (-15 + 6 * u))
    dh = 30 * u**2 * (1 - u)**2 / duration
    integral = duration * u**4 * (2.5 - 3 * u + u**2) + max(t - duration, 0)
    scale = direction * tau
    return (
        phase0 + scale * (initial_hz * t + change_hz * integral),
        scale * (initial_hz + change_hz * h),
        scale * change_hz * dh,
    )


def root_state(linkage, *args, **kwargs):
    """Evaluate a scalar angle and its first two phase derivatives."""
    phase, rate, accel = shaft(*args, **kwargs)
    angle, slope, curvature = linkage(phase)
    return phase, angle, slope * rate, curvature * rate**2 + slope * accel
