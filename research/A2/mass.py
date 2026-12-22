import sys, json
import numpy as np
from model import Wing


def report(c):
    w = Wing(c, 0.025, True)
    x = w.X @ np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1]])
    m = w.m
    CG = m @ x / m.sum()
    y = x - CG
    C = y.T @ (m[:, None] * y)
    J = np.eye(3) * (np.trace(C) + w.j.sum()) - C
    return dict(
        label=c["label"],
        g={k: round(1000 * v.sum(), 5) for k, v in w.parts.items()},
        L=w.props[:, 0].sum(),
        area=w.area.sum(),
        mass_g=1000 * m.sum(),
        cg_mm=(1000 * CG).tolist(),
        J=J.tolist(),
    )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(json.dumps(report(json.load(open(path)))))
