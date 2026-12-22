"""UVLM-side geometric arrays only. No wake or aerodynamic solve."""

import numpy as np
import model  # noqa: F401 - make A1 numerical helpers available
from interface import panels


class Port:
    def __init__(self, w, ns=16, nc=6):
        if not w.skin:
            raise ValueError("surface requires membrane nodes")
        self.w = w
        self.H, self.quads, self.P = panels(w.c, dict(x=w.X, tr=w.tr), ns, nc)

    def surface(self):
        return self.H @ self.w.x, self.H @ self.w.vel[:, :3], self.quads

    def advance(self, dt, angle, forces, body=None):
        # Quadrature point follows the same interpolation in the Newton trial.
        o = self.w.step(dt, angle, self.P.T @ forces, body)
        z = o["root"]
        x = self.w.x[self.w.roots]
        origin = 0 if body is None else body[1]
        return -z[:, :3].sum(0), -(z[:, 3:] + np.cross(x - origin, z[:, :3])).sum(0)
