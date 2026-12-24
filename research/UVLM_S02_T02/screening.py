"""Per-layer checks of selected surface, original film and rod skeleton."""

import numpy as np
import trimesh, contact, geometry
from fluid import finite


def bodies(path, mount, root):
    parts = sorted(
        trimesh.load(path).split(only_watertight=False), key=lambda p: -p.area
    )

    def body(exclude):
        a = np.concatenate(
            [p.triangles for i, p in enumerate(parts) if i not in exclude]
        )
        a = np.concatenate([a, a * [1, -1, 1]])
        a = -a[:, :, [1, 0, 2]]
        a[:, :, 0] -= root
        return contact.Body(a)

    return body([]), body(mount)


def screen(port, w, old, body, o):
    H = port.H
    c = port.c
    root = w.c["root"]
    d = {}
    for tag, u, tr, ref, prev in [
        ("ref", H @ w.x, port.faces, H @ w.X, H @ old),
        ("film", w.x, w.tr, w.X, old),
        ("rod", w.x, w.e, w.X, old),
    ]:
        finite(u)
        r = geometry.check(u[None], tr, ref, root, body, prev)
        d.update({tag + k: v[0] for k, v in r.items()})
    mid = geometry.check(
        (H @ ((w.x + old) / 2))[None], port.faces, H @ w.X, root, body, H @ old
    )
    d.update({"mid" + k: v[0] for k, v in mid.items()})
    r = geometry.ring((H @ w.x)[None], H @ old, c.ns, c.dt, c.flow @ port.T[0].T)
    d.update({k: v[0] for k, v in r.items()})
    d.update(
        slack=w.area @ (o["film"][:, 2] <= 0) / w.area.sum(),
        wrinkled=w.area @ (o["film"][:, 1] <= 0) / w.area.sum(),
    )
    mask = (H < -1e-10).any(1)
    d["patchHeight"] = abs((H @ w.x)[mask, 2]).max(initial=0.0)
    finite(list(d.values()))
    return d


def invalid(d):
    return (
        d["refbad"]
        or d["midbad"]
        or min(d["short"], d["clear"]) <= 1e-7
        or any(
            d[k + t] for k in ("film", "rod") for t in ["cross", "outside", "selfHit"]
        )
    )
