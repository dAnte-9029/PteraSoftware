"""From repo root after sourcing research/env.sh. No solver overrides."""
from time import perf_counter as clock

start = clock()
import csv, json, resource, sys
from pathlib import Path
import numpy as np
import pterasoftware as ps
from pterasoftware._aerodynamics_functions import get_kernel_thread_ceiling

Solver = ps.UnsteadyRingVortexLatticeMethodSolver
assert Path(ps.__file__).resolve() == Path("pterasoftware/__init__.py").resolve()
V = Path("validation/validation_study.py")
R = Path("research/results")
# Only execute the upstream data and kinematics definitions. Stop before Movement.
prefix = V.read_text().split("\nvalidation_movement =")[0]
before, after = prefix.split("NUM_CHORDWISE_PANELS = 3")
after = after.split("NUM_SPANWISE_SECTIONS = 3")[1]
setup = compile(before + after, str(V), "exec")
init = clock() - start


def case(
    c=3,
    s=6,
    n=40,
    b=2,
    w="P",
    m="joukowski",
    alpha=0,
    dx=0,
    static=False,
    frames=False,
    export=False,
    speed=2.9,
    trim=0.005,
    cap=None,
    history=False,
):
    """Rebuild the upstream rigid case. c,s per half, n intervals, b cycles.
    export returns the native solver for diagnostic queries. static returns the steady airplane.
    """
    assert w in ("P", "F")
    name = f"{w}{c}x{s}t{n}b{b}{m[0]}a{alpha}"
    t = clock()
    d = dict(__file__=str(V), NUM_CHORDWISE_PANELS=c, NUM_SPANWISE_SECTIONS=s)
    if trim == 0.005:
        exec(setup, d)
    else:
        exec(
            compile(
                (before + after).replace("TIP_INSET = 0.005", f"TIP_INSET = {trim}"),
                str(V),
                "exec",
            ),
            d,
        )
    am = d["validation_airplane_movement"]
    op = ps.OperatingPoint(rho=1.204, vCg__E=speed, alpha=alpha, nu=15.06e-6)
    if static or dx:
        # Alternate test fixture, translating the surfaces by -dx at unchanged CG.
        code = (
            prefix.split("# Create the Airplane.")[1]
            .split("validation_airplane = ")[1]
            .split("main_wing_cross_section_movements =")[0]
        )
        d.update(dx=dx, validation_flap_angle_at_start=0.0)
        a = eval(
            code.split("\n#")[0]
            .replace("(0.0, WING_MIDLINE", "(-dx, WING_MIDLINE")
            .strip(),
            d,
        )
        steady = ps.SteadyProblem(airplanes=[a], operating_point=op)
        ps.SteadyRingVortexLatticeMethodSolver(steady_problem=steady).run(
            calculate_streamlines=False
        )
        return a
    motion = ps.Movement(
        airplane_movements=[am],
        operating_point_movement=ps.OperatingPointMovement(base_operating_point=op),
        num_cycles=b,
        max_wake_rows=cap,
        delta_time=1 / (3.3 * n),
    )
    problem = ps.UnsteadyProblem(movement=motion, only_final_results=not history)
    solver = Solver(unsteady_problem=problem)
    t1 = clock()
    solver.run(
        prescribed_wake=w == "P",
        calculate_streamlines=False,
        show_progress=False,
        force_method=m,
    )
    t2 = clock()
    if export:
        return solver
    assert problem.num_steps == b * n + 1
    planes = [p.airplanes[0] for p in solver.steady_problems[-n - 1 :]]
    assert len(planes) == n + 1 and planes[0].wings[0].num_spanwise_panels == s
    rows = np.array([np.r_[a.forces_W, a.moments_W_Cg] for a in planes])
    tips = np.array(
        [
            [
                max(
                    (r for p in wing._panels.flat for r in (p.Frpp_G_Cg, p.Flpp_G_Cg)),
                    key=lambda r: abs(r[1]),
                )
                for wing in a.wings
            ]
            for a in planes
        ]
    )
    phi = np.arange(n + 1) / n
    expected = d["validation_flap_angle_series"](phi * 2 * np.pi)
    ang = np.rad2deg(np.arctan2(tips[:, :, 2], abs(tips[:, :, 1]) - 0.0025))
    info = dict(
        case=name,
        wake=w,
        chord=c,
        span=s,
        panels=2 * c * s,
        intervals=n,
        beats=b,
        method=m,
        alpha=alpha,
        init_s=init,
        build_s=t1 - t,
        solve_s=t2 - t1,
        solve_per_beat_s=(t2 - t1) / b,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        thread_cap=get_kernel_thread_ceiling(),
        angle_err_deg=np.max(abs(ang - expected[:, None])),
        max_Fy_N=max(abs(rows[:, 1])),
        max_Mx_Nm=max(abs(rows[:, 3])),
        max_Mz_Nm=max(abs(rows[:, 5])),
    )
    if frames:

        def wing_data(wing):
            grid = wing._panels
            mesh = np.array(
                [[p.Flpp_G_Cg for p in line] + [line[-1].Frpp_G_Cg] for line in grid]
                + [[p.Blpp_G_Cg for p in grid[-1]] + [grid[-1, -1].Brpp_G_Cg]]
            )
            return [mesh.round(6).tolist(), wing.gridWrvp_GP1_CgP1.round(6).tolist()]

        motion_data = [[wing_data(wing) for wing in a.wings] for a in planes]
        Path(".venv-a0/frames.json").write_text(json.dumps(motion_data))
    return info, np.c_[phi, rows, ang]


def run(args):
    info, arr = case(*args, frames=args == (3, 6, 40, 2, "F"))
    print(info, flush=True)
    np.savetxt(
        R / (info["case"] + ".csv"),
        arr,
        delimiter=",",
        header="phase,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm,right_deg,left_deg",
        comments="",
    )
    return info


if __name__ == "__main__":
    wake = sys.argv[1]
    cases = [(3, 6, 40, 2, wake)] + [
        (3, 6, 40, 2, wake, m) for m in ("pressure", "katz")
    ]
    cases += [(3, 6, n, 2, wake) for n in (20, 80, 120)]
    cases += [(3, 6, 40, b, wake) for b in (1, 3, 4)]
    cases += [
        (c, s, 40, 2, wake) for c, s in [(2, 4), (4, 8), (6, 12), (3, 12), (6, 6)]
    ]
    if wake == "P":
        cases += [(3, 6, 40, 2, wake, "joukowski", a) for a in (-1, 1, 2)]
        cases += [(6, 12, 80, 2, wake, m) for m in ("joukowski", "pressure", "katz")]
    for i, args in enumerate(cases):
        info = run(args)
        with open(R / f"timing{wake}.csv", "w" if i == 0 else "a") as f:
            out = csv.DictWriter(f, lineterminator="\n", fieldnames=info)
            if i == 0:
                out.writeheader()
            out.writerow(info)
