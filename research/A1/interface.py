"""Material interpolation, adjoint loads, modal state and resultant wrench."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import expm
from fem import gradients


def weights(x, tr, y):
    area, g = gradients(x, tr)
    rows = []
    values = []
    for p in y:
        w = np.einsum("ij,ijk->ik", p - x[tr[:, 0]], g)
        w[:, 0] += 1
        j = w.min(1).argmax()
        if min(w[j]) < -1.0e-8:
            raise ValueError("outside skin")
        rows.append(tr[j])
        values.append(w[j])
    return csr_matrix(
        (np.ravel(values), np.ravel(rows), 3 * np.arange(len(y) + 1)),
        shape=(len(y), len(x)),
    )


def panels(c, data, ns=19, nc=7, side=1):
    """Return material vertex map, quads and quarter-chord force point map.
    Winding chosen for upward normals in body axes on either side."""
    edge = np.array(c["edge"])
    s = np.linspace(0, 1, ns + 1)
    le = np.column_stack((s * edge[-1, 0], s * 0))
    te = np.column_stack((s * edge[-2, 0], np.interp(s * edge[-2, 0], *edge.T)))
    a = np.linspace(0, 1, nc + 1)[:, None, None]
    vertices = ((1 - a) * le + a * te).reshape(-1, 2)
    H = weights(data["x"][:, :2], data["tr"], vertices)
    i = np.arange(len(vertices)).reshape(nc + 1, ns + 1)[:-1, :-1].ravel()
    faces = np.array([i, i + ns + 1, i + ns + 2, i + 1]).T
    P = sum(w * H[j] for w, j in zip([0.375, 0.125, 0.125, 0.375], faces.T))
    return H, faces[:, ::side], P


def wrench(x, force, ref):
    return force.sum(0), np.cross(x - ref, force).sum(0)


def reaction(x, m, acc, external, ref):
    """Wing on driver, lumped translations. Include gravity in external if used."""
    return wrench(x, external - m[:, None] * acc, ref)


class Stepper:
    """Mass normalized transverse modes with piecewise constant generalized load."""

    def __init__(self, data, dt, zeta, n=12):
        self.phi = data["modes"][:, :n]
        self.w = data["hz"][:n] * 2 * np.pi
        if np.min(self.w) <= 0:
            raise ValueError("unstable tangent")
        self.A = np.array(
            [
                expm(dt * np.array([[0, 1, 0], [-w * w, -2 * zeta * w, 1], [0, 0, 0]]))[
                    :2
                ]
                for w in self.w
            ]
        )
        self.reset()

    def reset(self, state=None):
        self.y = np.zeros((len(self.w), 2)) if state is None else state.copy()

    def save(self):
        return self.y.copy()

    def step(self, normal_forces):
        self.y = np.einsum(
            "ijk,ik->ij", self.A, np.column_stack((self.y, self.phi.T @ normal_forces))
        )
        return self.phi @ self.y
