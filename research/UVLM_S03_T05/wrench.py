"""Pointwise wrench identities for paired rigid poses in right-handed frames."""

import numpy as np


def shift(load, offset):
    """Move (..., 6) loads to a point at offset (new minus old), same frame.

    Loads contain force then moment. Offsets broadcast over the load batch.
    Use consistent length units for offsets and moments.
    """
    force, moment = np.split(np.asarray(load), 2, axis=-1)
    if force.shape[-1] != 3 or np.shape(offset)[-1:] != (3,):
        raise ValueError("expected force, moment and three-vector offset")
    return np.concatenate((force, moment - np.cross(offset, force)), axis=-1)


def rotate(matrix, load):
    """Apply a body-to-world matrix to both vectors, without changing origin."""
    force, moment = np.split(np.asarray(load), 2, axis=-1)
    if np.shape(matrix)[-2:] != (3, 3) or force.shape[-1] != 3:
        raise ValueError("expected 3x3 matrix and six-vector")
    return np.concatenate(
        [np.einsum("...ij,...j->...i", matrix, v) for v in (force, moment)],
        axis=-1,
    )


def difference(a, b):
    """Split world load A minus B into projection, body load and arm terms.

    Each tuple holds rotation, body load at a common body datum and body
    offset to the desired reference. Supply compatible batch shapes.
    The projection uses the mean of individually shifted loads. The body
    term uses the mean offset. Integrate only after this decomposition.
    """
    ra, fa, ca = map(np.asarray, a)
    rb, fb, cb = map(np.asarray, b)
    mean = (ra + rb) / 2
    projection = rotate(ra - rb, (shift(fa, ca) + shift(fb, cb)) / 2)
    body = rotate(mean, shift(fa - fb, (ca + cb) / 2))
    arm = np.zeros_like(body)
    arm[..., 3:] = -np.cross(ca - cb, (fa[..., :3] + fb[..., :3]) / 2)
    return projection, body, rotate(mean, arm)
