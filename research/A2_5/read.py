"""Load one validated time layer, sides 0 right / 1 left. SI, Ptera geometry axes."""

import numpy as np


def frame(z, i, side, first=False):
    if not z["valid"][i] or z["flags"][i, 2]:
        raise ValueError("outside admitted motion")
    if i == 0 and not first:
        raise ValueError("need previous layer or cold start")
    tag = str(side)
    a, b, g = (z[t + tag + str(int(first))] for t in "ABG")
    j = z["order"][side]
    R = z["rowToG"][side]
    r = z["originG"][side]
    x = z["x"][i] @ R + r
    old = z["x"][max(i - 1, 0)] @ R + r
    P = z["P" + tag][i]
    V = z["V" + tag][i]
    np.testing.assert_allclose(z["H"][j] @ x, P, atol=1e-12, rtol=0)
    np.testing.assert_allclose(z["H"][j] @ (z["v"][i] @ R), V, atol=1e-12, rtol=0)
    points = a @ x + b @ old + g @ (z["dt"] * z["flowG"][None])
    return P, V, z["faces"][:, [3, 0, 1, 2]], points.reshape(-1, 5, 3)


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        with np.load(path, allow_pickle=False) as f:
            z = dict(f)
        for side in [0, 1]:
            for i in np.flatnonzero(z["valid"]):
                p, v, f, r = frame(z, i, side, i == np.argmax(z["valid"]))
                assert np.isfinite(r).all()
        print(path, z["scope"], len(p), len(f), z["step"][z["valid"]][[0, -1]])
