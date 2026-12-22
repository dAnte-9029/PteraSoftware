"""Planar equilibrium followed by transverse frame and membrane tangent."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, spsolve
from scipy.spatial import cKDTree
from wing import mesh


def assemble(n, d, k):
    i, j = np.broadcast_arrays(d[:, :, None], d[:, None, :])
    return sp.coo_matrix((k.ravel(), (i.ravel(), j.ravel())), (n, n)).tocsr()


def dofs(e):
    return (3 * e[..., None] + np.arange(3)).reshape(len(e), -1)


def section(pair):
    d, b = pair
    return np.pi * (d * d - b * b) / 4, np.pi * (d**4 - b**4) / 64


def beam(l, e, i, gj, ea, normal=False):
    """Local Euler-Bernoulli. normal -> (w, torsion, rotation about local y)."""
    k = np.zeros((6, 6))
    ids = [0, 2, 3, 5] if normal else [1, 2, 4, 5]
    b = -l if normal else l
    k[np.ix_(ids, ids)] = (
        e
        * i
        / l**3
        * np.array(
            [
                [12, 6 * b, -12, 6 * b],
                [6 * b, 4 * l * l, -6 * b, 2 * l * l],
                [-12, -6 * b, 12, -6 * b],
                [6 * b, 2 * l * l, -6 * b, 4 * l * l],
            ]
        )
    )
    ids = [1, 4] if normal else [0, 3]
    k[np.ix_(ids, ids)] = (gj if normal else ea) / l * np.array([[1, -1], [-1, 1]])
    return k


def gradients(x, tr):
    p = x[tr]
    m = np.concatenate((np.ones((*p.shape[:2], 1)), p), axis=2)
    area = np.linalg.det(m) / 2
    assert area.min() > 0
    return area, np.linalg.inv(m)[:, 1:]


def equilibrium(c, x, tr, frame, active, roots):
    area, g = gradients(x, tr)
    B = np.zeros((len(tr), 3, 9))
    B[:, 0, ::3] = g[:, 0]
    B[:, 1, 1::3] = g[:, 1]
    B[:, 2, ::3] = g[:, 1]
    B[:, 2, 1::3] = g[:, 0]
    C = np.diag(c["C"])
    P = B.transpose(0, 2, 1) * area[:, None, None]
    d = dofs(tr)
    K = frame + assemble(frame.shape[0], d, P @ C @ B)
    initial = np.array([c["T"], c["T"], 0.0])
    F = np.bincount(d.ravel(), weights=(P @ initial).ravel(), minlength=K.shape[0])
    u = np.zeros_like(F)
    u[active] = spsolve(K[active][:, active], -F[active])
    r = K @ u + F
    N = (B @ u[d, None])[:, :, 0] @ C + initial
    stress = N[:, [0, 2, 2, 1]].reshape(-1, 2, 2)
    sig, V = np.linalg.eigh(stress)
    # Regularization only for transverse tangent, never used to report equilibrium.
    tensile = (V * np.maximum(sig, c["floor"])[:, None, :]) @ V.transpose(0, 2, 1)
    kg = area[:, None, None] * g.transpose(0, 2, 1) @ tensile @ g
    info = dict(
        residual=np.max(abs(r[active])),
        initial=np.max(abs(F[active])),
        compression=area[sig[:, 0] < 0].sum() / area.sum(),
        clipped=area[sig[:, 0] < c["floor"]].sum() / area.sum(),
        stress=[sig.min(), sig.max()],
        plane=np.linalg.norm(u.reshape(-1, 3)[:, :2], axis=1).max(),
        reactions=r.reshape(-1, 3)[roots].tolist(),
    )
    return u, assemble(len(F), 3 * tr, kg), info, sig


def solve(c, h, stage=3, nm=10):
    x, tr, rods, roots, joints = mesh(c, h)
    n = len(x)
    e = np.vstack(rods)
    nodes = np.unique(e)
    free = np.setdiff1d(np.arange(n), nodes)
    area, g = gradients(x, tr)
    m = np.zeros(n)
    rot = np.zeros(n)
    frame = []
    normal = []
    axial = []
    lengths = []
    for j, edges in enumerate(rods):
        A, I = section(c["section"][min(j, 2)])
        lengths.append(0.0)
        for a, b in edges:
            l = np.linalg.norm(x[b] - x[a])
            lengths[-1] += l
            s, t = (x[b] - x[a]) / l
            R = np.array([[s, t], [-t, s]])
            for out, flag in [(frame, False), (normal, True)]:
                Q = np.eye(3)
                k = int(flag)
                Q[k : k + 2, k : k + 2] = R
                U = np.kron(np.eye(2), Q)
                out.append(
                    U.T @ beam(l, c["E"], I, 2 * I * c["G"], A * c["E"], flag) @ U
                )
            axial.append(A * c["E"] / l * np.array([-s, -t, 0, s, t, 0]))
            m[[a, b]] += l * (A * c["rho"] + (c["tape"] if stage > 1 else 0)) / 2
            rot[[a, b]] += l * I * c["rho"] / 2
    d = dofs(e)
    K = assemble(3 * n, d, np.array(normal))
    plane_frame = assemble(3 * n, d, np.array(frame))
    if "spring" in c:
        from joints import compliance

        K = compliance(K, d, normal, rods, joints, c["spring"], [1, 2])
        plane_frame = compliance(plane_frame, d, frame, rods, joints, c["spring"], [2])
    info = dict(lengths=lengths, area=area.sum(), nodes=n, beams=len(e), tri=len(tr))
    skin = np.bincount(tr.ravel(), np.repeat(area / 3, 3), minlength=n)
    if stage > 1:
        m[joints] += c["joint"]
        m[roots] += c["mount"]
        if stage == 3:
            m += skin * c["cloth"]
        else:
            nearest = nodes[cKDTree(x[nodes]).query(x)[1]]
            m += c["cloth"] * np.bincount(nearest, skin, minlength=n)
    active = np.ones((n, 3), bool)
    active[free, 1:] = False
    active[roots] = False
    plane = np.zeros((n, 3))
    sigma = np.zeros((len(tr), 2))
    # Eliminate the transverse trace slope adjacent to the bonded leading edge.
    T = sp.eye(3 * n, format="lil")
    if stage == 3:
        a = active.copy()
        a[free, 1] = True
        u, kg, stats, sigma = equilibrium(
            c, x, tr, plane_frame, np.flatnonzero(a), roots
        )
        plane[:, :2] = u.reshape(n, 3)[:, :2]
        force = (np.array(axial) * u[d]).sum(1)
        q = force / np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)
        K = (
            K
            + kg
            + assemble(3 * n, 3 * e, q[:, None, None] * np.array([[1, -1], [-1, 1]]))
        )
        info.update(stats)
        le = np.unique(rods[0])
        le = le[np.argsort(x[le, 0])]
        near = np.unique(tr[np.isin(tr, le).sum(1) == 2])
        for i in np.intersect1d(near, free):
            j = np.clip(np.searchsorted(x[le, 0], x[i, 0]), 1, len(le) - 1)
            a, b = le[j - 1 : j + 1]
            f = (x[i, 0] - x[a, 0]) / (x[b, 0] - x[a, 0])
            active[i, 0] = False
            T[3 * i, 3 * i] = 0.0
            T[3 * i, [3 * a, 3 * b, 3 * a + 1, 3 * b + 1]] = [
                1 - f,
                f,
                (1 - f) * x[i, 1],
                f * x[i, 1],
            ]
    else:
        active[free] = False
    T = T.tocsr()[:, active.ravel()]
    M = sp.diags(np.column_stack((m, rot, rot)).ravel())
    k = (T.T @ K @ T).tocsc()
    mass = (T.T @ M @ T).tocsc()
    val, v = eigsh(
        k, k=nm, M=mass, sigma=0, v0=np.random.default_rng(42).normal(size=k.shape[0])
    )
    hz = np.sign(val) * np.sqrt(abs(val)) / (2 * np.pi)
    shapes = (T @ v)[::3]
    load = np.zeros(3 * n)
    load[::3] = -m * 9.81
    sol = T @ spsolve(k, T.T @ load)
    reactions = (K @ sol - load).reshape(-1, 3)
    # Raw tangent support resultant. Compare with external balance after clipping.
    pos = np.column_stack((x, np.zeros(n)))
    cg = m @ pos / m.sum()
    Y = pos - cg
    cov = Y.T @ (m[:, None] * Y)
    moment = np.cross(pos, np.column_stack((np.zeros((n, 2)), reactions[:, 0]))).sum(0)[
        :2
    ] + reactions[:, 1:].sum(0)
    tip = x[:, 0].argmax()
    info.update(
        hz=hz.tolist(),
        mass=m.sum(),
        cg=cg.tolist(),
        inertia=(np.eye(3) * np.trace(cov) - cov).tolist(),
        tip=sol[3 * tip],
        peak=max(abs(sol[::3])),
        balance=[sum(reactions[:, 0]), *moment],
        dof=k.shape[0],
    )
    return info, dict(
        x=pos,
        tr=tr,
        edges=e,
        groups=np.repeat(np.arange(6), list(map(len, rods))),
        roots=roots,
        joints=joints,
        m=m,
        plane=plane,
        sigma=sigma,
        static=sol[::3],
        modes=shapes,
        hz=hz,
    )
