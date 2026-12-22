"""Component probe: prescribed strengths and solution velocity. No wake or flow solve."""

from types import SimpleNamespace as S
import numpy as np, sys, csv
from transfer import stencil, pull, instantaneous, work
from pterasoftware._panel import Panel
from pterasoftware._unsteady_ring_vortex_lattice_method import (
    UnsteadyRingVortexLatticeMethodSolver as Solver,
)


def native(x, y, ns, dt, wind, first=False, loads=False):
    k = int(not first)

    def sheet(z):
        grid = z.reshape(-1, ns + 1, 3)
        panels = np.empty((len(grid) - 1, ns), object)
        for i, j in np.ndindex(panels.shape):
            v = grid[[i, i, i + 1, i + 1], [j + 1, j, j, j + 1]]
            p = Panel(*v, i == 0, i == len(grid) - 2)
            for key, a in zip(["Fr", "Fl", "Bl", "Br"], v):
                setattr(p, "_" + key + "pp_GP1_CgP1", a)
            p.is_left_edge = j == 0
            p.is_right_edge = j == ns - 1
            panels[i, j] = p
        return S(
            airplanes=[
                S(
                    wings=[
                        S(
                            _panels=panels,
                            num_chordwise_panels=len(panels),
                            num_spanwise_panels=ns,
                        )
                    ]
                )
            ]
        )

    cases = [sheet(y), sheet(x)] if k else [sheet(x)]
    ps = cases[k].airplanes[0].wings[0]._panels.ravel()
    op = S(rho=1.2, vInf_GP1__E=wind)
    n = len(ps)
    s = S(
        _get_steady_problem_at=lambda i: cases[i],
        _operating_point_at=lambda i: op,
        _delta_time=dt,
        _current_step=k,
        _current_operating_point=op,
        _current_airplanes=cases[k].airplanes,
        _num_panels=n,
    )
    corners = [np.empty((n, 3)) for _ in range(4)]
    for tag, z in zip(["Fr", "Fl", "Bl", "Br"], corners):
        setattr(s, "_listStack" + tag + "brvp_GP1_CgP1", [z, z])
    Solver._initialize_panel_vortices_at(s, k)
    s._stackCpp_GP1_CgP1 = np.array([p.Cpp_GP1_CgP1 for p in ps])
    points = []
    for j, tag in enumerate("rflb"):
        u, v = corners[j - 1], corners[j]
        points.append((u + v) / 2)
        setattr(s, "_stackCblvp" + tag + "_GP1_CgP1", points[-1])
        setattr(s, "_lastStackCblvp" + tag + "_GP1_CgP1", points[-1])
        setattr(s, "_stack" + tag.upper() + "brv_GP1", v - u)
    P = np.stack(points + [s._stackCpp_GP1_CgP1], 1)
    if not loads:
        return P
    s._panel_areas = np.array([p.area for p in ps])
    s._stackUnitNormals_GP1 = np.array([p.unitNormal_GP1 for p in ps])
    s._current_bound_vortex_strengths = np.sin(np.arange(n) * 0.234)
    s._last_bound_vortex_strengths = 0.98 * s._current_bound_vortex_strengths
    s._apply_body_rate = lambda r, v: v
    s._calculate_solution_velocity = lambda **kw: np.broadcast_to(wind, (n, 3)).copy()
    s._calculate_current_movement_velocities = lambda x, y: x * 0
    s._process_panel_loads_hook = lambda f, m: setattr(s, "res", (f, m))

    def trace(frame, event, arg):
        if (
            event == "return"
            and frame.f_code == Solver._calculate_loads_joukowski.__code__
        ):
            s.F = np.stack(
                [
                    frame.f_locals[t + "LegForces_GP1"]
                    for t in ["right", "front", "left", "back"]
                ]
                + [frame.f_locals["unsteady_forces_GP1"]],
                1,
            )
        return trace

    save = sys.gettrace()
    try:
        sys.settrace(trace)
        Solver._calculate_loads_joukowski(s)
    finally:
        sys.settrace(save)
    assert np.allclose(np.cross(P, s.F).sum(1), s.res[1], rtol=0, atol=1e-12)
    assert np.allclose(s.F.sum(1), s.res[0], rtol=0, atol=1e-12)
    return P, s.F


def probe(data, label):
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(9)
    for side in [1, -1]:
        ns = int(data["ns"])
        H = (
            data["H"]
            .reshape(-1, ns + 1, data["H"].shape[1])[:, ::side]
            .reshape(data["H"].shape)
        )
        # local span/aft/down -> Ptera aft/right/up then superposed SE(3)
        Q = (
            np.array([[0, side, 0], [1, 0, 0], [0, 0, -1]])
            @ Rotation.from_rotvec([0.34, 0.2, -0.15]).as_matrix().T
        )
        i = (
            int(np.argmax(np.where(data["valid"], data["beta"], -np.inf)))
            if "valid" in data
            else 1
        )
        x, y = data["x"][i] @ Q + [0.6, 0.2 * side, 0.15], data["x"][i - 1] @ Q + [
            0.6,
            0.2 * side,
            0.15,
        ]
        v, vo = data["v"][i] @ Q, data["v"][i - 1] @ Q
        omega = np.array([0.21, -0.35, 0.41])
        v += np.cross(omega, x) + [0.4, 0.1, -0.2]
        vo += np.cross(omega, y) + [0.4, 0.1, -0.2]
        dt = float(data["dt"])
        wind = np.array([7.4, 0.3, -0.2])
        r = np.array([0.2, 0.3, 0.1])
        for first in [True, False]:
            maps = stencil(H, ns, first)

            def points(x, y, w):
                return native(H @ x, H @ y, ns, dt, w, first)

            p, F = native(H @ x, H @ y, ns, dt, wind, first, True)
            err = np.max(
                abs(
                    p.reshape(-1, 3)
                    - sum(a @ b for a, b in zip(maps, [x, y, dt * wind[None]]))
                )
            )
            assert err < 1e-12
            h = rng.normal(size=x.shape)
            ho = rng.normal(size=x.shape)
            w = rng.normal(size=3)
            U = points(v, vo, 0 * wind)
            D = points(h, ho, 0 * wind)
            fd = [
                abs(
                    (
                        points(x + e * h, y + e * ho, wind)
                        - points(x - e * h, y - e * ho, wind)
                    )
                    / (2 * e)
                    - D
                ).max()
                for e in [1e-2, 1e-4, 1e-6]
            ]
            assert max(fd) < 2e-9
            for kind in ["native", "cp", "couple", "mixed"]:
                f = rng.normal(size=p.shape)
                if kind == "cp":
                    f[:, :4] = 0
                if kind == "couple":
                    f[:, 1] = -f[:, 0]
                    f[:, 2:] = 0
                if kind == "native":
                    f = F
                ref = [
                    f.sum((0, 1)),
                    np.cross(p - r, f).sum((0, 1)),
                    (U * f).sum(),
                    (D * f).sum(),
                ]
                scale = np.linalg.norm(f, axis=2).sum()
                den = scale * np.array(
                    [
                        1,
                        np.linalg.norm(p - r, axis=2).max(),
                        np.linalg.norm(U, axis=2).max(),
                        np.linalg.norm(D, axis=2).max(),
                    ]
                )
                for mode in ["old", "history", "couple"]:
                    if mode == "old":
                        load = maps[0][1::5].T @ f.sum(1)
                        a = [
                            load.sum(0),
                            np.cross(x - r, load).sum(0),
                            (v * load).sum(),
                            (h * load).sum(),
                        ]
                    elif mode == "history":
                        l, b, g = pull(maps, f)
                        a = [
                            (l + b).sum(0),
                            (np.cross(x - r, l) + np.cross(y - r, b)).sum(0)
                            + np.cross(dt * wind, g[0]),
                            (l * v + b * vo).sum(),
                            (l * h + b * ho).sum(),
                        ]
                    else:
                        load = instantaneous(maps, f, x, y, wind * dt)
                        a = [
                            load[0].sum(0),
                            np.cross(x - r, load[0]).sum(0) + load[1],
                            *[
                                work(load, u, w, x, y, t, wind * 0, wind * dt)
                                for u, t in [(v, vo), (h, ho)]
                            ],
                        ]
                    e = np.array([np.linalg.norm(i - j) for i, j in zip(a, ref)])
                    if mode != "old":
                        assert max(e / den) < 1e-9
                    yield [
                        label,
                        side,
                        first,
                        kind,
                        mode,
                        err,
                        *fd,
                        *e,
                        *den,
                        *list(e / den),
                    ]


if __name__ == "__main__":
    out = csv.writer(sys.stdout)
    out.writerow(
        "case side first kind mode point FD2 FD4 FD6 F M power virtual dF dM dP dW rF rM rP rW".split()
    )
    for path in sys.argv[1:]:
        with np.load(path) as data:
            out.writerows(probe(data, path.split("/")[-1]))
