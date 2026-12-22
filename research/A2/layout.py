import triangle, numpy as np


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
        line(te(l), te(r), len(rods) + 1)
    line(rods[0][0], rods[1][0], len(rods) + 1)
    line(rods[1][0], edge[0], len(rods) + 1)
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
    beams = [data["segments"][tags == i].astype(int) for i in range(1, len(rods) + 1)]
    sets = [set(e.ravel()) for e in beams]
    joints = []
    for i, j in [(0, 1)] + [(i, j) for i in range(2) for j in range(2, len(rods))]:
        (k,) = sets[i] & sets[j]
        joints.append(k)
    roots = [point(a) for a, b in rods[:2]]
    assert len(set(joints + roots)) == 3 + 2 * len(c["ribs"])
    for (a, b), e in zip(rods, beams):
        assert np.isclose(
            np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1).sum(),
            np.linalg.norm(np.subtract(a, b)),
        )
    return x, tr, beams, roots, joints
