"""Limited-age symmetric wake deformation with a prescribed moving lattice."""

import numpy as np
from fluid import aero, check
from replay import wake
from inflow import bound


def convect(grid, release, rings, c, active, cut, substeps, evaluate):
    """evaluate(points, rings) returns induction only, zero at segment endpoints."""
    if not 0 < active <= cut <= len(release) or substeps < 1:
        raise ValueError("invalid active region")
    if grid.shape != (2, len(release) + 1, c.ns + 1, 3):
        raise ValueError("grid includes the attached line")
    result = grid.copy()
    for _ in range(substeps):
        p = result[0, :active].reshape(-1, 3)
        v = evaluate(p, rings) + evaluate(
            p, wake(result[:, : cut + 1], release[-cut:], cut, c)
        )
        result += c.flow * (c.dt / substeps)
        result[0, :active] += v.reshape(active, c.ns + 1, 3) * (c.dt / substeps)
        result[1, :active] = result[0, :active, ::-1] * [1, -1, 1]
    return result


def circulation(c, points, previous, normal, corners, induction):
    """Solve both wings. induction is wake-only at current collocation points."""
    n = len(points)
    b = bound(corners, np.ones(n), c)
    count = np.zeros(3, np.int64)
    tensor = aero.expanded_velocities_from_ring_vortices(
        points, *b[0], b[1], b[2], count, None, c.nu
    )
    if count.any():
        raise ArithmeticError("singular collocation")
    mat = np.einsum("ijk,ik->ij", tensor, normal)
    rhs = np.sum(((points - previous) / c.dt - induction - c.flow) * normal, 1)
    gamma = np.linalg.solve(mat, rhs)
    check(mat @ gamma - rhs, 1e-8)
    return gamma, gamma.reshape(2, c.nc, c.ns)[:, -1].copy()
