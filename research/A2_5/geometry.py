"""Row-major material grid. Geometry operations in local span/aft/down."""

import numpy as np
import contact


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(a, b):
    return (a * b).sum(-1)


def unit(a):
    return a / np.maximum(norm(a)[..., None], 1e-30)


def adjacent(tr):
    edges = {}
    pairs = []
    for j, row in enumerate(tr):
        for a, b in zip(row, np.roll(row, 1)):
            k = tuple(sorted((a, b)))
            if k in edges:
                pairs.append([edges[k], j])
            edges[k] = j
    return np.array(pairs or [[0, 0]], dtype=int).T


def check(x, faces, ref, offset, bodies, prev):
    # bodies already expressed in local coordinates, including reflection of fixed STL
    m = len(faces[0])
    tr = (
        faces
        if m == 3
        else (
            np.c_[faces, faces[:, 1]]
            if m == 2
            else np.stack((faces[:, [0, 1, 2]], faces[:, [2, 3, 0]]), 1).reshape(-1, 3)
        )
    )
    raw = bodies[0].scan(x, tr, True)
    ext = bodies[1].scan(x, tr, False)
    if m == 4:
        raw = np.bitwise_or.reduce(raw.reshape(len(x), -1, 2), 2)
        ext = ext.reshape(len(x), -1, 2).max(2)
    ids = np.unique(faces)
    lateral = x[:, ids, 0] + offset
    s = lateral.min(1)
    r = dict(
        y=s,
        at=ids[lateral.argmin(1)],
        gap=2 * np.maximum(0, s),
        cross=s <= 0,
        body=(raw & 1).any(1),
        outside=ext.any(1),
        selfHit=(raw > 1).any(1),
        bodyFace=np.where((raw & 1).any(1), (raw & 1).argmax(1), -1),
    )
    if m == 2:
        return r

    def vectors(v):
        a = v[:, faces]
        e = np.roll(a, -1, 2) - a
        w = np.cross(e, np.roll(e, -1, 2))
        n = w.mean(2)
        return n, w

    n, w = vectors(np.concatenate([prev[None], x]))
    b, _ = vectors(ref[None])
    weight = norm(b[0])
    N = unit(n)
    n = n[1:]
    jac = dot(w[1:], N[1:, :, None]).min(2) / weight
    time = dot(N[1:], N[:-1])
    i, j = adjacent(faces)
    sp = dot(N[1:, i], N[1:, j])
    bad = (jac <= 1e-8) | (time <= 0) | (raw > 1)
    for idx in (i, j):
        k, l = np.where(sp <= 0)
        bad[k, idx[l]] = True
    r.update(
        area=(norm(n) / weight).min(1),
        areaFace=(norm(n) / weight).argmin(1),
        jac=jac.min(1),
        jacFace=jac.argmin(1),
        jump=time.min(1),
        jumpFace=time.argmin(1),
        adj=sp.min(1),
        adjFace=i[sp.argmin(1)],
        warp=dot(unit(w[1:]), N[1:, :, None]).min((1, 2)),
        badArea=bad @ weight / weight.sum(),
        bad=(bad.any(1) | (s <= 0) | r["outside"] | ~np.isfinite(x).all((1, 2))),
    )
    return r


def ring(x, prev, ns, dt, flow):
    # Rows of bound vertices and last panel's lagged downstream offset
    a = x.reshape(len(x), -1, ns + 1, 3)
    last = a[:, -1]
    old = np.concatenate([prev[None, -ns - 1 :], last[:-1]])
    v = np.concatenate(
        [
            0.75 * a[:, :-1] + 0.25 * a[:, 1:],
            (last + 0.25 * (flow * dt + old - last))[:, None],
        ],
        1,
    )
    cp = 0.125 * (a[:, :-1, :-1] + a[:, :-1, 1:]) + 0.375 * (
        a[:, 1:, :-1] + a[:, 1:, 1:]
    )
    id = np.arange(cp.shape[1] * ns).reshape(-1, ns)
    p = np.pad(id, 1, constant_values=-1)
    l = []
    ids = []
    for b, c, u, t in [
        (v[:, :, :-1], v[:, :, 1:], p[:-1, 1:-1], p[1:, 1:-1]),
        (v[:, :-1], v[:, 1:], p[1:-1, :-1], p[1:-1, 1:]),
    ]:
        l.append(np.concatenate((b, c), 3).reshape(len(x), -1, 6))
        ids.append(np.stack((u.ravel(), t.ravel()), 1))
    lines = np.concatenate(l, 1)
    length = norm(lines[:, :, :3] - lines[:, :, 3:])
    d = contact.nearest(cp.reshape(len(x), -1, 3), lines, np.concatenate(ids))
    return dict(
        short=length.min(1),
        shortID=length.argmin(1),
        clear=d[:, 0],
        cp=d[:, 1],
        vortex=d[:, 2],
    )
