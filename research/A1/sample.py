"""Sample the prescribed driver independently of elastic states."""

from pathlib import Path
import sys, json, numpy as np
from wing import drive, motion


def pin(c, q, side=1):
    t = np.asarray(q) + c["offset"]
    return np.stack(
        [
            -c["radius"] * np.cos(t),
            side * c["pin"] * np.ones_like(t),
            c["radius"] * np.sin(t),
        ],
        axis=-1,
    )


def export(root, f=5.0):
    with np.load(root / "S3_20.npz") as data:
        c = json.loads(str(data["config"]))
        x = data["x"][data["roots"]]
    q = np.linspace(0, 2 * np.pi, 721)
    result = dict(
        q=q, t=q / (2 * np.pi * f), stroke=np.stack(drive(c, q, 2 * np.pi * f), axis=1)
    )
    for side, prefix in [(1, "right"), (-1, "left")]:
        crank = pin(c, q, side)
        hub = np.array([0.0, side * c["root"], 0.0])
        result[prefix + "_pin"] = crank
        fields = zip(*(motion(c, x, t, 2 * np.pi * f, side=side) for t in q))
        for key, val in zip(["x", "v", "a", "R", "omega", "alpha"], fields):
            result[prefix + "_" + key] = np.array(val)
        # Transform the drive rod into a frame rotated only by the flapping angle.
        b = result["stroke"][:, 0]
        lever = crank - hub
        residual = side * np.sin(b) * lever[:, 1] + np.cos(b) * lever[:, 2]
        assert max(abs(residual)) < 1e-12
        assert np.ptp(np.linalg.norm(lever, axis=1)) < 1e-12
    np.savez_compressed(root / "driver.npz", **result)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
