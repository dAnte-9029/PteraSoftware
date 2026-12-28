"""Section transport for a single root-first strip sequence (PyTorch)."""

import torch


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def unit(a):
    size = torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    if not torch.isfinite(size).all() or (size <= 1e-12).any():
        raise ValueError("undefined direction")
    return a / size


def frame(span, chord, forward):
    """Return span, transported zero, projected chord and signed twist pair.

    All vectors have shape (..., stations, 3). Orient span consistently
    across both wings. Supply the body forward axis in the same frame,
    broadcastable to the first station. The twist pair is cosine and sine.
    """
    s = unit(span)
    c = unit(chord - s * dot(chord, s))
    first = s[..., 0, :]
    axes = [unit(forward - first * dot(first, forward))]
    for i in range(1, s.shape[-2]):
        a, b = s[..., i - 1, :], s[..., i, :]
        denom = 1 + dot(a, b)
        if (denom < 1e-8).any():
            raise ValueError("ambiguous transport across a reversal")
        v = axes[-1]
        axes.append(unit(v - (a + b) * dot(v, b) / denom))
    zero = torch.stack(axes, -2)
    return s, zero, c, dot(zero, c), dot(torch.linalg.cross(s, zero), c)


def retwist(base, donor, forward):
    """Replace twist only. Each input is (span, front minus rear, offset).

    Offset is a material vector from the section origin. Rotate it with
    the chord, preserving spanwise shear, length and out-of-plane shape.
    """
    span, chord, offset = base
    s, zero, old, _, _ = frame(span, chord, forward)
    _, _, _, cosine, sine = frame(*donor[:2], forward)
    new = cosine * zero + sine * torch.linalg.cross(s, zero)

    def rotate(v):
        return (dot(v, s) * s + dot(v, old) * new
                + dot(v, torch.linalg.cross(s, old)) * torch.linalg.cross(s, new))

    return rotate(chord), rotate(offset)


def derivatives(function, position, velocity, acceleration):
    """Value and first two time derivatives of a smooth tensor map."""
    jvp = torch.func.jvp

    def tangent(x, v):
        return jvp(function, (x,), (v,))[1]

    speed, accel = jvp(tangent, (position, velocity), (velocity, acceleration))
    return function(position), speed, accel
