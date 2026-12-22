"""Embed recorded samples only. Last available cycle for each baseline."""

import sys, json
from pathlib import Path
import numpy as np
import model  # noqa: F401 - make A1 numerical helpers available
from interface import weights
from diagnose import stress
from analysis import norm
from interface import panels


def clip(d):
    with np.load(d / "mesh.npz") as z:
        m = dict(z)
    c = json.loads(str(m["c"]))
    X = m["X"]
    t = m["tr"]
    a, b = m["roots"]
    p = sorted(d.glob("[0-9][0-9].npz"))[-1]
    with np.load(p) as z:
        x = z["Xt"]
        r = z["rotation"][:, a]
        film = z["film"]
        beta = z["beta"]
        local = x @ r
        tip = X[:, 0].argmax()
        sigma = stress(m, z)
        edge = np.array(c["edge"])
        s = np.array([0.25, 0.50, 0.75, 0.90]) * edge[-1, 0]
        W = weights(
            X[:, :2], t, np.vstack([np.c_[s, 0 * s], np.c_[s, np.interp(s, *edge.T)]])
        )
        Z = (W @ local.transpose(1, 0, 2).reshape(len(X), -1)).reshape(8, len(x), 3)
        chord = Z[4:] - Z[:4]
        twist = np.rad2deg(np.arctan2(chord[:, :, 2], chord[:, :, 1]))
        H, F, _ = panels(c, dict(x=X, tr=t), 16, 6)
        records = np.stack(
            [
                np.rad2deg(beta),
                norm(local[:, tip] - X[tip]) * 1000,
                z["slide"] * 1000,
                np.rad2deg(z["phi"] - beta),
                z["root"][:, 0, 4],
                sigma.max(1),
                film[:, :, 2].max(1),
                100 * (film[:, :, 3] <= 0) @ m["area"] / m["area"].sum(),
                *twist,
            ]
        )

        def val(u, k):
            return np.asarray(u).round(k).tolist()

        return dict(
            name=c["label"],
            hz=int(m["f"]),
            cycle=int(p.stem),
            root=c["root"],
            rear=c["rear"],
            radius=c["radius"],
            pin=c["pin"],
            offset=c["offset"],
            X=val(X, 6),
            nodes=val(x, 6),
            E=m["e"].tolist(),
            G=m["group"].tolist(),
            T=t.tolist(),
            roots=[int(a), int(b)],
            Y=val(records, 5),
            N=val(film[:, :, 2], 1),
            S=val(sigma, 1),
            L=(film[:, :, 3] <= 0).astype(int).tolist(),
            P=val(H.toarray(), 8),
            F=F.tolist(),
        )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    clips = [clip(p) for p in sorted(root.glob(sys.argv[2])) if p.is_dir()]
    assert clips
    (root / "wing.html").write_text(
        Path("viewer.html.in")
        .read_text()
        .replace("__DATA__", json.dumps(clips, separators=(",", ":"), allow_nan=False)),
        encoding="utf8",
    )
