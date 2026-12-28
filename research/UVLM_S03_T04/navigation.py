"""Continuous heading and course for time-ordered forward-right-down samples."""

import numpy as np


def horizontal_angles(posture, velocity):
    """Return heading and track in radians, unwrapped independently.

    Posture maps body vectors into the horizontal reference frame.
    Velocity is inertial, at the selected point in that reference frame.
    Each sample must have a defined horizontal direction. Adjacent
    samples must resolve turns to less than half a revolution.
    """
    rotation = np.asarray(posture, dtype=float)
    speed = np.asarray(velocity, dtype=float)
    if speed.ndim != 2 or speed.shape[1] != 3 or rotation.shape != speed.shape + (3,):
        raise ValueError("Expected matching vector and rotation histories")

    def azimuth(vectors):
        x, y, z = vectors.T
        horizontal = np.hypot(x, y)
        if not np.isfinite(vectors).all() or np.any(horizontal <= 1e-12 * np.abs(z)):
            raise ValueError("Undefined horizontal direction")
        return np.unwrap(np.arctan2(y, x))

    return azimuth(rotation[:, :, 0]), azimuth(speed)


def sideslip(air_velocity):
    """Signed radians from the body symmetry plane, using vehicle minus air."""
    vectors = np.asarray(air_velocity, dtype=float)
    if vectors.shape[-1:] != (3,) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite body velocity vectors")
    if np.any(np.all(vectors == 0, axis=-1)):
        raise ValueError("Undefined sideslip at zero airspeed")
    x, y, z = np.moveaxis(vectors, -1, 0)
    return np.arctan2(y, np.hypot(x, z))
