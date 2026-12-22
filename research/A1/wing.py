"""SI. Reference chart (outboard, aft, down). Output in forward/right/down."""

import numpy as np
import triangle
from scipy.spatial.transform import Rotation


def phase(c, count, hall):
    return 2 * np.pi * (np.asarray(count) - hall) / (c["counts"] * c["ratio"])


def drive(c, q, rate=1.0, acc=0.0):
    q = q + c["offset"]
    k = c["radius"] / (c["root"] - c["pin"])
    u = k * np.sin(q)
    d = k * np.cos(q)
    h = 1 + u * u
    return (
        np.arctan(u),
        d / h * rate,
        (-u / h - 2 * u * d * d / h**2) * rate**2 + d / h * acc,
    )


def motion(c, x, q, rate, acc=0.0, side=1, v=0.0, a=0.0, body=None):
    """Row vectors. body=(R, origin, velocity, acceleration, omega, alpha) in world."""
    b, w, g = drive(c, q, rate, acc)
    r = Rotation.from_rotvec([-side * b, 0, 0]).as_matrix()
    m = (
        r
        @ np.diag([1, side, 1])
        @ Rotation.from_rotvec([0, c["incidence"], 0]).as_matrix()
        @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    )
    arm = (x + [c["gap"], 0, 0]) @ m.T
    p = arm + [0, side * c["root"], 0]
    W = np.array([-side * w, 0.0, 0.0])
    G = np.array([-side * g, 0.0, 0.0])
    rel = np.broadcast_to(v, x.shape) @ m.T
    vel = rel + np.cross(W, arm)
    ac = np.broadcast_to(a, x.shape) @ m.T + np.cross(G, arm) + np.cross(W, vel + rel)
    if body is not None:
        R, X, V, A, O, H = body
        p = p @ R.T
        vel = vel @ R.T
        ac = A + ac @ R.T + np.cross(H, p) + np.cross(O, 2 * vel + np.cross(O, p))
        vel = V + vel + np.cross(O, p)
        p = X + p
        W = R @ W
        G = H + R @ G + np.cross(O, W)
        W = O + W
        m = R @ m
    return p, vel, ac, m @ np.diag([side, 1, 1]), W, G


def mesh(c, h):
    edge = np.array(c["edge"])
    L = edge[-1, 0]

    def te(s):
        return np.array([s, np.interp(s, *edge.T)])

    B = np.sqrt(c["brace"] ** 2 - c["rear"] ** 2)
    rods = [[[0.0, 0.0], [L, 0.0]], [[0.0, c["rear"]], [B, 0.0]]] + [
        [[s, 0.0], te(t)] for s, t in c["ribs"]
    ]
    pts = []
    seg = []
    marks = []

    def point(p):
        k = tuple(np.round(p, 12))
        if k not in pts:
            pts.append(k)
        return pts.index(k)

    def subdivide(a, b, i):
        ids = [
            point(p)
            for p in np.linspace(
                a, b, 1 + int(np.ceil(np.linalg.norm(np.subtract(b, a)) / h))
            )
        ]
        for j, k in zip(ids, ids[1:]):
            if j != k:
                seg.append([j, k])
                marks.append(i)

    def line(a, b, i):
        seg.append([point(a), point(b)])
        marks.append(i)

    for i, (a, b) in enumerate(rods):
        line(a, b, i + 1)
    outline = sorted(set(edge[:, 0]) | {t for s, t in c["ribs"]})
    for l, r in zip(outline, outline[1:]):
        line(te(l), te(r), 7)
    line(rods[0][0], rods[1][0], 7)
    line(rods[1][0], edge[0], 7)
    coarse = triangle.triangulate(
        dict(vertices=pts, segments=seg, segment_markers=marks), "pQ"
    )
    pts = list(map(tuple, coarse["vertices"].round(12)))
    seg = []
    marks = []
    for (a, b), tag in zip(coarse["segments"], coarse["segment_markers"].ravel()):
        subdivide(pts[a], pts[b], tag)
    data = triangle.triangulate(
        dict(vertices=pts, segments=seg, segment_markers=marks), f"pq24a{h*h/2:.10f}Q"
    )
    x = data["vertices"]
    tr = data["triangles"].astype(int)
    tags = data["segment_markers"].ravel()
    beams = [data["segments"][tags == i].astype(int) for i in range(1, 7)]
    sets = [set(e.ravel()) for e in beams]
    joints = []
    for i, j in [(0, 1)] + [(i, j) for i in range(2) for j in range(2, 6)]:
        (k,) = sets[i] & sets[j]
        joints.append(k)
    roots = [point(a) for a, b in rods[:2]]
    assert len(set(joints + roots)) == 11
    for (a, b), e in zip(rods, beams):
        assert np.isclose(
            np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1).sum(),
            np.linalg.norm(np.subtract(a, b)),
        )
    return x, tr, beams, roots, joints
