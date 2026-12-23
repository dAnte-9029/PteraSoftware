"""Rolling prescribed-wake adapter. SI, G axes, stationary origin."""

from pathlib import Path
from types import SimpleNamespace as S
import sys
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/A2_5")]
from pterasoftware._panel import Panel
from pterasoftware._unsteady_ring_vortex_lattice_method import (
    UnsteadyRingVortexLatticeMethodSolver as Solver,
)
from pterasoftware import _aerodynamics_functions as aero
from transfer import pull, instantaneous, work

assert Path(aero.__file__).resolve().parent == ROOT / "pterasoftware"
norm = lambda x: np.linalg.norm(x, axis=-1)
peak = lambda x: float(np.max(abs(x), initial=0.0))


def check(x, tol=1e-10):
    if not peak(x) <= tol:
        raise ArithmeticError((peak(x), tol))


def wing(x, ns, chord):
    grid = x.reshape(-1, ns + 1, 3)
    a = np.empty((len(grid) - 1, ns), object)
    for i, j in np.ndindex(a.shape):
        v = grid[[i, i, i + 1, i + 1], [j + 1, j, j, j + 1]]
        p = Panel(*v, i == 0, i == len(a) - 1)
        for tag, b in zip(("Fr", "Fl", "Bl", "Br"), v):
            setattr(p, "_" + tag + "pp_GP1_CgP1", b)
        p.local_chordwise_position = i
        p.local_spanwise_position = j
        p.is_left_edge = j == 0
        p.is_right_edge = j == ns - 1
        a[i, j] = p
    w = S(
        _panels=a,
        num_chordwise_panels=len(a),
        num_spanwise_panels=ns,
        standard_mean_chord=chord,
    )
    w._record_wake_points = lambda g: setattr(w, "gridWrvp_GP1_CgP1", g.copy())
    return w


def geometry(x, old, c, first):
    wings = [wing(u, c.ns, c.chord) for u in x]

    def case(ws):
        return S(airplanes=[S(wings=ws)])

    now = case(wings)
    prev = now if first else case([wing(u, c.ns, c.chord) for u in old])
    op = S(rho=c.rho, nu=c.nu, vInf_GP1__E=c.flow, surfaceReflect_T_act_GP1_CgP1=None)
    n = c.ns * c.nc * 2
    k = int(not first)
    s = S(
        _get_steady_problem_at=lambda i: now if i == k else prev,
        _operating_point_at=lambda i: op,
        _delta_time=c.dt,
        _current_operating_point=op,
        _current_airplanes=now.airplanes,
        _num_panels=n,
        _currentVInf_GP1__E=c.flow,
    )
    corners = np.empty((4, n, 3))
    for a, u in zip(("Fr", "Fl", "Bl", "Br"), corners):
        setattr(s, "_listStack" + a + "brvp_GP1_CgP1", [u, u])
        setattr(s, "_stack" + a + "brvp_GP1_CgP1", u)
    Solver._initialize_panel_vortices_at(s, k)
    panels = [p for w in wings for p in w._panels.flat]
    s._panel_areas = np.array([p.area for p in panels])
    s._stackUnitNormals_GP1 = np.array([p.unitNormal_GP1 for p in panels])
    s._stackCpp_GP1_CgP1 = np.array([p.Cpp_GP1_CgP1 for p in panels])
    s._current_bound_r_c0s = np.zeros((n, 4))
    s.te = np.array([p.is_trailing_edge for p in panels])
    s._current_bound_r_c0s[s.te, 3] = 0.03 * c.chord
    s.points = np.concatenate(
        [(corners + np.roll(corners, 1, axis=0)) / 2, s._stackCpp_GP1_CgP1[None]]
    )
    s.corners = corners
    s.edge = np.concatenate(
        [
            corners[2, s.te].reshape(2, -1, 3),
            corners[3, s.te].reshape(2, -1, 3)[:, -1:],
        ],
        1,
    )
    s._apply_body_rate = lambda p, v, *args: v
    return s


def wake(grid, release, k, c):
    g = grid
    pts = [
        u.reshape(-1, 3)
        for u in (g[:, 1:, 1:], g[:, :-1, 1:], g[:, :-1, :-1], g[:, 1:, :-1])
    ]
    strength = release[:k][::-1].transpose(1, 0, 2).flatten()
    age = np.tile(np.repeat(np.arange(1, k + 1) * c.dt, c.ns), 2)
    return pts, strength, np.full((len(age), 4), 0.03 * c.chord), age


def native_wake(a, b, k, c, previous):
    """Invoke both upstream wake builders on a short regression sequence."""
    n = c.nc * c.ns
    a._num_steps = k + 2
    a._max_wake_rows = None
    a._prescribed_wake = True
    a._convectionOmegasRad_GP1__E = lambda: None
    a._get_steady_problem_at = lambda i: S(airplanes=b._current_airplanes)
    a._per_wing_panel_offsets = [[0, n]]
    a._per_wing_num_spanwise_panels = [[c.ns] * 2]
    a._per_wing_num_chordwise_panels = [[c.nc] * 2]
    a._per_wing_spanwise_cumsum = [[0, c.ns]]
    for t, v in zip(("Bl", "Br"), b.corners[2:]):
        setattr(a, "_listStack" + t + "brvp_GP1_CgP1", {k + 1: v})
    out = []
    for name in [
        "_listStack" + t + "wrvp_GP1_CgP1" for t in ("Br", "Fr", "Fl", "Bl")
    ] + ["_list_wake_vortex_strengths", "_list_wake_r_c0s"]:
        v = np.empty(
            ((k + 1) * 2 * c.ns, 3) if "Stack" in name else ((k + 1) * 2 * c.ns,)
        )
        setattr(
            a, name, {k: None if previous is None else previous[len(out)], k + 1: v}
        )
        out.append(v)
    Solver._populate_next_airplanes_wake_vortex_points(a)
    Solver._populate_next_airplanes_wake_vortices(a)
    return out


def edge_ids(rows, ns):
    """Directed ring endpoints in Br, Fr, Fl, Bl order, distinct wing blocks."""
    g = np.arange(2 * (rows + 1) * (ns + 1)).reshape(2, rows + 1, ns + 1)
    corners = np.array(
        [
            v.ravel()
            for v in (g[:, 1:, 1:], g[:, :-1, 1:], g[:, :-1, :-1], g[:, 1:, :-1])
        ]
    )
    return np.stack([corners.ravel(), np.roll(corners, -1, axis=0).ravel()], 1)


def proximity(points, b, w, ns):
    # Keep each point's owner even when two different points coincide.
    radius = 0.001
    p = points.reshape(-1, 3)
    n = len(b[0])
    nc = n // (2 * ns)
    k = len(w[0]) // (2 * ns)
    a = np.vstack(b + w)
    e = np.vstack(b[1:] + b[:1] + w[1:] + w[:1])
    ids = edge_ids(nc, ns)
    # Only the newest wake front can share endpoints with a bound segment.
    # Every other wake segment is tested unconditionally within the search tube.
    owner = np.full(len(a), -1, dtype=int)
    owner[: 4 * n] = np.arange(4 * n)
    if k:
        wake_front = 4 * n + len(w[0]) + np.arange(2)[:, None] * k * ns + np.arange(ns)
        te = 3 * n + np.arange(n).reshape(2, nc, ns)[:, -1]
        owner[wake_front] = te
    eps = 64 * np.finfo(float).eps * max(1.0, peak(a[: 4 * n]), peak(e[: 4 * n]))
    nodes = np.empty((ids.max() + 1, 3))
    nodes[ids[:, 0]] = a[: 4 * n]
    check(nodes[ids[:, 0]] - a[: 4 * n], eps)
    check(nodes[ids[:, 1]] - e[: 4 * n], eps)
    if k:
        check(a[wake_front] - e[te], eps)
        check(e[wake_front] - a[te], eps)
    check(p[: 4 * n] - (a[: 4 * n] + e[: 4 * n]) / 2, eps)
    use = np.minimum(a[:, 0], e[:, 0]) <= p[:, 0].max() + radius
    a, e, owner = a[use], e[use], owner[use]
    d = e - a
    lengths = norm(d)
    if lengths.min() <= aero.EPS:
        raise ArithmeticError("degenerate segment")
    near = cKDTree((a + e) / 2).sparse_distance_matrix(
        cKDTree(p), lengths.max() / 2 + radius + eps, output_type="ndarray"
    )
    i, j = near["i"], near["j"]
    candidate = (owner[i] >= 0) & (j < 4 * n)
    keys = np.sort(ids, axis=1)
    shared = candidate.copy()
    shared[candidate] = (keys[owner[i[candidate]]] == keys[j[candidate]]).all(1)
    i, j = i[~shared], j[~shared]
    u, v = p[j] - a[i], d[i]
    distance = norm(u - v * np.clip((u * v).sum(1) / (v * v).sum(1), 0, 1)[:, None])
    return int((distance < radius).sum()), float(distance.min(initial=radius))


def solve(s, k, c, previous, last, velocity, wake_data, reference=False):
    n = s._num_panels
    s._current_step = k
    s._last_bound_vortex_strengths = last
    s._current_bound_vortex_strengths = np.ones(n)
    s._stackLastCpp_GP1_CgP1 = previous[4]
    s._calculate_current_movement_velocities = (
        lambda p, q: Solver._calculate_current_movement_velocities(s, p, q)
    )
    if not k and c.seed:
        s._calculate_current_movement_velocities = lambda p, q: -velocity[
            (
                4
                if p is s._stackCpp_GP1_CgP1
                else next(i for i, u in enumerate(s.points) if np.shares_memory(p, u))
            )
        ]
    for j, t in enumerate("rflb"):
        setattr(s, "_stackCblvp" + t + "_GP1_CgP1", s.points[j])
        setattr(s, "_lastStackCblvp" + t + "_GP1_CgP1", previous[j])
        setattr(s, "_stack" + t.upper() + "brv_GP1", s.corners[j] - s.corners[j - 1])
    w, gw, rw, age = wake_data
    for t, v in zip(("Br", "Fr", "Fl", "Bl"), w):
        setattr(s, "_currentStack" + t + "wrvp_GP1_CgP1", v)
    s._current_wake_vortex_strengths = gw
    s._current_wake_r_c0s = rw
    s._current_wake_vortex_ages = age
    b = [s.corners[j] for j in (-1, 0, 1, 2)]
    rb = s._current_bound_r_c0s
    cp = s.points[4]
    normal = s._stackUnitNormals_GP1
    move = velocity if not k and c.seed else (s.points - previous) / c.dt
    counts = np.zeros((2, 3), np.int64)

    def induced(p, bound):
        if bound:
            return aero.collapsed_velocities_from_ring_vortices(
                p, *b, s._current_bound_vortex_strengths, rb, counts[0], None, c.nu
            )
        return (
            aero.collapsed_velocities_from_ring_vortices(
                p, *w, gw, rw, counts[1], age, c.nu
            )
            if k
            else np.zeros_like(p)
        )

    if reference:
        Solver._calculate_wing_wing_influences(s)
        Solver._calculate_freestream_wing_influences(s)
        Solver._calculate_wake_wing_influences(s)
        Solver._calculate_vortex_strengths(s)
        s._calculate_induced_velocity = (
            lambda *args: Solver._calculate_induced_velocity(s, *args)
        )
        s._calculate_solution_velocity = (
            lambda **kw: Solver._calculate_solution_velocity(s, **kw)
        )
    else:
        tensor = aero.expanded_velocities_from_ring_vortices(
            cp, *b, np.ones(n), rb, counts[0], None, c.nu
        )
        A = np.einsum("ijk,ik->ij", tensor, normal)
        targets, index = np.unique(
            s.points[:4].reshape(-1, 3), axis=0, return_inverse=True
        )
        allp = np.vstack([cp, targets])
        wake_v = induced(allp, False)
        rhs = -np.einsum("ij,ij->i", wake_v[:n] + c.flow - move[4], normal)
        s._current_bound_vortex_strengths = np.linalg.solve(A, rhs)
        full = induced(allp, True) + wake_v + c.flow
        values = full[n:][index.ravel()].reshape(4, n, 3)
        s._calculate_solution_velocity = lambda stackP_GP1_CgP1, **kw: values[
            next(
                i
                for i, p in enumerate(s.points)
                if np.shares_memory(stackP_GP1_CgP1, p)
            )
        ]
        s.samples = (full[:n] - c.flow)[[0, n // 2, n - 1]]
        # Separate normal-velocity query with reversed source order.
        independent = induced(cp, True)
        if k:
            independent += aero.collapsed_velocities_from_ring_vortices(
                cp,
                *[v[::-1].copy() for v in w],
                gw[::-1].copy(),
                rw[::-1].copy(),
                counts[1],
                age[::-1].copy(),
                c.nu,
            )
        residual = peak(((independent + c.flow - move[4]) * normal).sum(1))
        near, dist = proximity(s.points, b, w, c.ns)
        s.diag = dict(
            condition=np.linalg.cond(A),
            normalAbs=residual,
            normalRel=residual / max(norm(c.flow), norm(move[4]).max()),
            near=near,
            clearanceCap=dist,
        )
        s.diag.update(
            zip(
                "boundDeg boundStart boundEnd wakeDeg wakeStart wakeEnd".split(),
                counts.flatten(),
            )
        )
        if counts.any() or near and dist < 1e-12:
            raise ArithmeticError((counts, dist))
        check(s.diag["normalRel"], 1e-8)

    def capture(f, m):
        loc = sys._getframe(1).f_locals
        s.F = np.stack(
            [loc[t + "LegForces_GP1"] for t in ("right", "front", "left", "back")]
            + [loc["unsteady_forces_GP1"]],
            1,
        )
        s.back = loc["effective_back_line_vortex_strengths"].copy()
        s.f = f
        s.m = m

    s._process_panel_loads_hook = capture
    Solver._calculate_loads_joukowski(s)
    s.gamma = s._current_bound_vortex_strengths
    return s


def mapped(x, y, c, first, shift):
    """Independent point construction for positions, velocities and variations."""
    a = x.reshape(-1, c.ns + 1, 3)
    q = 0.75 * a[:-1] + 0.25 * a[1:]
    rear = a[-1] + shift / 4
    if not first:
        rear += (y.reshape(a.shape)[-1] - a[-1]) / 4
    g = np.concatenate([q, rear[None]])
    m = (a[:, 1:] + a[:, :-1]) / 2
    l = (g[1:] + g[:-1]) / 2
    f = (g[:, 1:] + g[:, :-1]) / 2
    return np.stack(
        [l[:, 1:], f[:-1], l[:, :-1], f[1:], 0.25 * m[:-1] + 0.75 * m[1:]], 2
    ).reshape(-1, 5, 3)


def validate(s, c, z, k, old, velocity, rng):
    d = s.diag
    j = k % c.period
    h = (k - 1) % c.period if k else 0
    F = s.F
    P = s.points.transpose(1, 0, 2)
    U = velocity.transpose(1, 0, 2)
    V = (P - old.transpose(1, 0, 2)) / c.dt
    df = s.gamma - s._last_bound_vortex_strengths
    d["back"] = peak(s.back[s.te] - df[s.te])
    d["unsteady"] = peak(
        F[:, 4]
        + (df * c.rho * s._panel_areas / c.dt)[:, None] * s._stackUnitNormals_GP1
    )
    check(d["back"])
    check(d["unsteady"])
    f = s.f.sum(0)
    m = s.m.sum(0)
    scale = norm(F).sum()
    arm = norm(P).max()
    d.update(zip("Fx Fy Fz Mx My Mz".split(), [*f, *m]))
    d.update(
        thrust=-f[0],
        power=(U * F).sum(),
        bdfPower=(V * F).sum(),
        velocityGap=norm(V - U).max(),
        forceScale=scale,
        arm=arm,
    )

    def metric(name, err, den, tol=1e-9):
        a = peak(np.asarray(err))
        r = a / den if den else a
        d[name + "Abs"] = a
        d[name + "Rel"] = r
        check(r, tol)

    metric("mirrorY", f[1], scale, 1e-7)
    for t, i in [("X", 0), ("Z", 2)]:
        metric("mirror" + t, m[i], scale * arm, 1e-7)
    metric("totalF", F.sum((0, 1)) - f, scale)
    metric("totalM", np.cross(P, F).sum((0, 1)) - m, scale * arm)
    metric("hookF", F.sum(1) - s.f, scale)
    metric("hookM", np.cross(P, F).sum(1) - s.m, scale * arm)
    d["gammaMirror"] = peak(
        s.gamma[: c.nc * c.ns].reshape(-1, c.ns)
        - s.gamma[c.nc * c.ns :].reshape(-1, c.ns)[:, ::-1]
    )
    omega = np.array([0.37, -0.21, 0.19])
    offset = c.dt * c.flow
    first = k == 0
    for side in range(2):
        key = str(side)
        H = z["H"][z["order"][side]]
        R = z["rowToG"][side]
        x, y = [z["x"][a] @ R + z["originG"][side] for a in (j, h)]
        v, w = [z["v"][a] @ R for a in (j, h)]
        maps = [z[t + key + str(int(first))] for t in "ABG"]
        b = slice(side * c.nc * c.ns, (side + 1) * c.nc * c.ns)
        p = mapped(H @ x, H @ y, c, first, offset)
        check(p - P[b])
        D = F[b]
        l, r, g = pull(maps, D)
        load = instantaneous(maps, D, x, y, offset)
        a = s.f[b].sum(0)
        moment = s.m[b].sum(0)
        wind_m = np.cross(offset, g[0])
        for name, val in [
            ("lag", np.cross(x, l).sum(0) + np.cross(y, r).sum(0) + wind_m),
            ("now", np.cross(x, load[0]).sum(0) + load[1]),
        ]:
            metric(name + "M" + key, val - moment, scale * arm)
        metric("pullF" + key, (l + r).sum(0) - a, scale)
        metric("currentF" + key, load[0].sum(0) - a, scale)
        metric("pointM" + key, np.cross(p, D).sum((0, 1)) - moment, scale * arm)
        d.update(
            {
                t + key + ax: u
                for t, vec in [("couple", load[1]), ("wind", wind_m)]
                for ax, u in zip("XYZ", vec)
            }
        )
        for kind, u, t in [
            ("power", v, w),
            ("virtual", rng.normal(size=x.shape), rng.normal(size=x.shape)),
        ]:
            du = mapped(H @ u, H @ t, c, first, 0)
            if kind == "power":
                check(du - U[b])
            target = (du * D).sum()
            den = scale * norm(du).max()
            metric(kind + "Lag" + key, (l * u + r * t).sum() - target, den)
            total = work(load, u, omega, x, y, t, offset * 0, offset)
            metric(kind + "Now" + key, total - target, den)
            if kind == "power":
                d["drift" + key] = total - (u * load[0]).sum() - omega @ load[1]
                if k >= 1:
                    prev = (
                        z["x"][(k - 2) % c.period if k > 1 else 0] @ R
                        + z["originG"][side]
                    )
                    bd = ((x - y) * l + (y - prev) * r).sum() / c.dt
                    metric("bdf" + key, bd - (V[b] * D).sum(), scale * norm(V).max())
                else:
                    d["bdf" + key + "Abs"] = d["bdf" + key + "Rel"] = 0.0
            elif k % max(1, c.period // 4) < 2:
                delta = 1e-4
                fd = (
                    mapped(H @ (x + delta * u), H @ (y + delta * t), c, first, offset)
                    - mapped(H @ (x - delta * u), H @ (y - delta * t), c, first, offset)
                ) / (2 * delta)
                metric("fd" + key, ((fd - du) * D).sum(), den)
            else:
                d["fd" + key + "Abs"] = d["fd" + key + "Rel"] = 0.0
    if not np.isfinite(list(d.values())).all():
        raise FloatingPointError(k)
    return d
