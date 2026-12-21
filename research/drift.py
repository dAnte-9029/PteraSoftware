"""Where does the small lateral residual arise? Same final support, vary wake memory."""
from run import case, np
from analyze import save, rms

rows = []
for wake, cap in [("P", None), ("F", 80), ("F", None)]:
    solver = case(b=7, w=wake, history=True, export=True, cap=cap)
    for beat in range(1, 8):
        planes = [
            p.airplanes[0]
            for p in solver.steady_problems[40 * (beat - 1) + 1 : 40 * beat + 1]
        ]
        a = planes[-1]

        def mirror(X, Y):
            return np.max(np.linalg.norm(X - Y[:, ::-1] * [1, -1, 1], axis=2))

        left, right = [wing.gridWrvp_GP1_CgP1 for wing in a.wings]
        body = [
            np.array([[p.Cpp_G_Cg for p in line] for line in wing._panels])
            for wing in a.wings
        ]
        rows.append(
            dict(
                wake=wake,
                cap=cap,
                beat=beat,
                rows=len(left) - 1,
                panel_m=mirror(*body),
                wake_m=mirror(left, right),
                near_m=mirror(left[:11], right[:11]),
                max_Fy_N=max(abs(x.forces_W[1]) for x in planes),
                rms_N=rms(np.array([x.forces_W[2] for x in planes])),
            )
        )
save("drift", rows)
