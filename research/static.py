from run import case, ps, Solver, np, R, csv


def loads(plane):
    return np.r_[plane.forces_G, plane.moments_G_Cg, -plane.forces_W[2]]


rows = []
for alpha in (0, 4):
    a = case(alpha=alpha, static=True)
    rows.append(["steady", alpha, 0, *loads(a)])
    if alpha:
        dx = 0.03
        shifted = case(alpha=alpha, dx=dx)
        rows.append(["shift", alpha, dx, *loads(shifted)])
        np.testing.assert_allclose(
            shifted.moments_G_Cg,
            a.moments_G_Cg - np.cross([dx, 0, 0], a.forces_G),
            atol=1e-10,
        )
        np.testing.assert_allclose(shifted.forces_G, a.forces_G, atol=1e-10)
    wm = [
        ps.WingMovement(
            base_wing=w,
            wing_cross_section_movements=[
                ps.WingCrossSectionMovement(base_wing_cross_section=cs)
                for cs in w.wing_cross_sections
            ],
        )
        for w in a.wings
    ]
    am = ps.AirplaneMovement(base_airplane=a, wing_movements=wm)
    op = ps.OperatingPoint(rho=1.204, vCg__E=2.9, alpha=alpha, nu=15.06e-6)
    for steps in [30, 120, 240] if alpha else [30]:
        move = ps.Movement(
            airplane_movements=[am],
            operating_point_movement=ps.OperatingPointMovement(base_operating_point=op),
            delta_time=0.072 / 3 / 2.9,
            num_steps=steps + 1,
        )
        solver = Solver(
            unsteady_problem=ps.UnsteadyProblem(movement=move, only_final_results=True)
        )
        solver.run(calculate_streamlines=False, show_progress=False)
        result = loads(solver.steady_problems[-1].airplanes[0])
        if not alpha:
            assert np.max(abs(result)) < 1e-10
        rows.append(["UVLM", alpha, steps, *result])
with open(R / "static.csv", "w") as f:
    csv.writer(f, lineterminator="\n").writerows(
        [
            [
                "method",
                "alpha",
                "intervals_or_dx_m",
                "FxG",
                "FyG",
                "FzG",
                "MxG",
                "MyG",
                "MzG",
                "lift_N",
            ],
            *rows,
        ]
    )
