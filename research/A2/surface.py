import sys, json
from pathlib import Path
import numpy as np
import model  # noqa: F401 - make A1 numerical helpers available
from interface import panels
from analysis import norm
import csv
from concurrent.futures import ProcessPoolExecutor


def inspect(d):
    with np.load(d / "mesh.npz") as m:
        c = json.loads(str(m["c"]))
        X = m["X"]
        t = m["tr"]
        e = m["e"]
    H, faces, _ = panels(c, dict(x=X, tr=t), ns=16, nc=6)

    def normals(x):
        p = x[:, faces]
        return np.cross(p[:, :, 2] - p[:, :, 0], p[:, :, 3] - p[:, :, 1])

    ref = norm(normals((H @ X)[None]))
    worst = np.ones(4)
    k = 0
    for file in sorted(d.glob("[0-9][0-9].npz")):
        with np.load(file) as z:
            x = z["Xt"]
            r = z["rotation"]
            n = len(x)
            k += 1
            film = z["film"]
            J = np.sqrt(
                np.maximum(
                    0, np.prod(1 + 2 * (film[:, :, 3:] - c["T"] / c["C"]), axis=-1)
                )
            )
            p = (
                (H @ x.transpose(1, 0, 2).reshape(len(X), -1))
                .reshape(-1, n, 3)
                .transpose(1, 0, 2)
            )
            a = normals(p)
            size = norm(a)
            a = (a / size[:, :, None]).reshape(n, 6, 16, 3)
            b = min(
                (a[:, :, 1:] * a[:, :, :-1]).sum(-1).min(),
                (a[:, 1:] * a[:, :-1]).sum(-1).min(),
            )
            ct = np.sum(r[:, e[:, 0]] * r[:, e[:, 1]], axis=(2, 3))
            worst = np.minimum(
                worst, [J.min(), (size / ref).min(), b, (ct.min() - 1) / 2]
            )
    return [d.name, k, *worst[:3], np.rad2deg(np.arccos(np.clip(worst[3], -1, 1)))]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with ProcessPoolExecutor(6) as pool:
        rows = list(
            pool.map(
                inspect,
                sorted(
                    d
                    for d in root.glob("W*_*")
                    if d.is_dir()
                    and (d / "10.npz").exists()
                    and not d.name.endswith("_mass")
                ),
            )
        )
    with (root / "surface.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "cycles",
                "min_area_ratio",
                "min_quad_ratio",
                "min_neighbor_cos",
                "max_element_rotation_deg",
            ]
        )
        w.writerows(rows)
