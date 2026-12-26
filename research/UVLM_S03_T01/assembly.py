"""SI, instantaneous body components about the prescribed origin.
Last axis is Cartesian. Leading axes can index time and sides.
"""

import numpy as np
from numpy import cross


def join(a, b):
    return np.concatenate((a, b), axis=-1)


def dot(a, b):
    return (a * b).sum(-1)


def about(load, point):
    return join(load[..., :3], load[..., 3:] - cross(point, load[..., :3]))


def total(x, f, couple=0):
    return join(f.sum(-2), (cross(x, f) + couple).sum(-2))


def parallel(m, x):
    return m[..., None, None] * (
        dot(x, x)[..., None, None] * np.eye(3) - x[..., None] * x[..., None, :]
    )


def combine(m, x, J):
    """J contains centroidal tensors already oriented in the common axes."""
    mass = m.sum(-1)
    c = (x * m[..., None]).sum(-2) / mass[..., None]
    I = (J + parallel(m, x)).sum(-3)
    return mass, c, I, I - parallel(mass, c)


def install(m, local, J, origin, rotation):
    return combine(
        m,
        origin + (rotation @ local[..., None])[..., 0],
        rotation @ J @ rotation.swapaxes(-1, -2),
    )


def rigid(m, c, I, v, w, a, alpha):
    """Rigid resultant from centroid acceleration and Euler's equation."""
    vc = v + cross(w, c)
    ac = a + cross(alpha, c) + cross(w, cross(w, c))
    D = join(m * ac, alpha @ I.T + cross(w, w @ I.T) + cross(c, m * ac))
    P = join(m * vc, w @ I.T + cross(c, m * vc))
    return D, P, (m * dot(vc, vc) + dot(w, w @ I.T)) / 2


def absolute(r, rel, acc, v, w, a, alpha):
    """Transport a cloud of material points, including isotropic spins."""
    v, w, a, alpha = [u[..., None, :] for u in (v, w, a, alpha)]
    dr = rel[..., :3]
    spin = rel[..., 3:]
    vel = v + dr + cross(w, r)
    dv = a + acc[..., :3] + cross(alpha, r) + cross(w, vel - v + dr)
    return vel, w + spin, dv, alpha + acc[..., 3:] + cross(w, spin)


def cloud(m, J, r, vel, spin, dv, dspin):
    p = m[..., None] * vel
    h = (J @ spin[..., None])[..., 0]
    mom = total(r, p, h)
    inertia = total(
        r, m[..., None] * dv, (J @ dspin[..., None])[..., 0] + cross(spin, h)
    )
    K = 0.5 * (dot(p, vel) + dot(h, spin)).sum(-1)
    return inertia, mom, K


def components(q, T):
    return join(q[..., :3] @ T, np.linalg.det(T) * (q[..., 3:] @ T))


def drag(x, c, area, rho, relative, w):
    local = relative[..., None, :] + cross(w[..., None, :], x - c)
    f = -0.5 * rho * area * abs(local) * local
    return about(total(x - c, f), -c), dot(f, local), f


def paths(body, external, roots, full, wing_external):
    return body - external - roots, full - external - wing_external


def work(load, v, w):
    return dot(load[..., :3], v) + dot(load[..., 3:], w)


def rate(load, v, mom):
    return join(load[..., :3], load[..., 3:] - cross(v, mom[..., :3]))


def defect(momentum, rhs, dt):
    delta = np.diff(momentum, axis=0)
    return delta - dt * rhs[1:], delta - dt * 0.5 * (rhs[1:] + rhs[:-1])


def hold(times, hz):
    """Index of latest command at each solver timestamp relative to epoch."""
    return np.floor(times * hz).astype(np.int64)
