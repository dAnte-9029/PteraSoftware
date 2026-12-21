"""Wake geometry and total velocity at paired fixed points at the last step."""
from run import case, np
from analyze import save

out = []
for c, s, n, b, w in [(3, 6, n, 3, w) for n in (20, 40, 80, 120) for w in "PF"] + [
    (6, 12, 80, 3, w) for w in "PF"
]:
    solver = case(c, s, n, b, w, export=True)
    a = solver.steady_problems[-1].airplanes[0]
    R, L = [wing.gridWrvp_GP1_CgP1 for wing in a.wings]
    mismatch = np.linalg.norm(R - L[:, ::-1] * [1, -1, 1], axis=2)
    for X in (0.2, 0.4, 0.8, 1.6, 2.4, 3.5):
        points = np.array(
            [
                [X, side * y, z]
                for side in (1, -1)
                for y in (0.03, 0.1, 0.17)
                for z in (-0.03, 0, 0.03)
            ]
        )
        V = solver._calculate_solution_velocity(points)
        err = np.linalg.norm(V[:9] - V[9:] * [1, -1, 1], axis=1)
        out.append(
            dict(
                c=c,
                s=s,
                n=n,
                b=b,
                w=w,
                station_m=X,
                max_pair_gap_to_station_m=np.max(mismatch[R[:, :, 0] <= X]),
                max_velocity_asym_mps=max(err),
                vz_center_mps=V[4, 2],
                rms_vz_mps=np.mean(V[:, 2] ** 2) ** 0.5,
            )
        )
    save("probes", out)
