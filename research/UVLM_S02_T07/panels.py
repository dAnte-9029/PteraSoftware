"""Quasi-steady strip loads at moved points. Row-vector G components."""

import numpy as np


def rotate(x, axis, angle):
    a = np.asarray(angle)[..., None]
    k = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    return (
        x * np.cos(a)
        + np.cross(k, x) * np.sin(a)
        + k * np.sum(k * x, axis=-1, keepdims=True) * (1 - np.cos(a))
    )


def pose(x, hinge, axis, angle, rate):
    """Return position and joint velocity relative to a rigid base."""
    arm = rotate(x - hinge, axis, angle)
    return (
        hinge + arm,
        np.cross(axis / np.linalg.norm(axis, axis=-1, keepdims=True), arm)
        * np.asarray(rate)[..., None],
    )


def forces(v, x, span, chord, area, rho, slope, cd0, k, limit):
    """v is air minus station velocity with induction already included."""
    span = span / np.linalg.norm(span, axis=-1, keepdims=True)
    projected = v - (v * span).sum(-1, keepdims=True) * span
    speed = np.linalg.norm(projected, axis=-1)
    direction = projected / np.maximum(speed[..., None], 1.0e-9)
    raw = np.arctan2(
        (np.cross(chord, direction) * span).sum(-1),
        np.clip((chord * direction).sum(-1), -1 + 1.0e-6, 1 - 1.0e-6),
    )
    cl = slope * np.clip(raw, -limit, limit)
    cd = cd0 + k * cl**2
    q = 0.5 * rho * speed**2
    f = (q * area)[..., None] * (
        cl[..., None] * np.cross(span, direction) + cd[..., None] * direction
    )
    return np.concatenate((f, np.cross(x, f)), axis=-1), raw, q
