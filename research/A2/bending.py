"""Optional quadratic curvature energy, exact for affine displacement patch."""

import numpy as np
from scipy import sparse as sp


def curvature(X, t, B, D):
    edges = {}
    rows = []
    cols = []
    coeff = []
    for i, tri in enumerate(t):
        for a, b in zip(tri, np.roll(tri, 1)):
            key = tuple(sorted((a, b)))
            if key not in edges:
                edges[key] = i
                continue
            j = edges.pop(key)
            u = X[b, :2] - X[a, :2]
            l = np.linalg.norm(u)
            n = np.array([-u[1], u[0]]) / l
            scale = np.sqrt(D * l * l * 1.5 / (B[i, 0] + B[j, 0]))
            row = len(rows) // 6
            for k, sign in [(i, 1), (j, -1)]:
                rows.extend([row] * 3)
                cols.extend(t[k])
                coeff.extend(scale * sign * (n @ B[k, 1:].reshape(2, 3)))
    L = sp.csr_matrix((coeff, (rows, cols)), shape=(len(rows) // 6, len(X)))
    assert np.max(abs(L @ X)) < 1e-9
    return L.T @ L
