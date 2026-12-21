"""Probe the strip mass convention on the repository's own fixture."""
from run import R, csv, np
import runpy

make = runpy.run_path(
    "tests/integration/test_aeroelastic_unsteady_ring_vortex_lattice_method.py"
)["_make_aeroelastic_solver"]
p = make(wing_density=0.01).unsteady_problem
wing = p.steady_problems[0].airplanes[0].wings[0]
mass = p._calculate_mass_matrix(wing)
J, I = p._calculate_strip_inertias(wing, wing.num_spanwise_panels, mass)
with open(R / "strip.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "strip",
            "area_m2",
            "physical_mass_kg",
            "effective_mass_kg",
            "J_native",
            "J_scalar",
            "I_native",
            "I_scalar",
        ]
    )
    Js, Is = p._calculate_strip_inertias(wing, wing.num_spanwise_panels, mass[:, :, :1])
    for i in range(len(J)):
        area = sum(panel.area for panel in wing._panels[:, i])
        w.writerow(
            [
                i,
                area,
                area * p.wing_density,
                mass[:, i, :].sum(),
                J[i],
                Js[i],
                I[i],
                Is[i],
            ]
        )
    np.testing.assert_allclose(J, 3 * Js)
    np.testing.assert_allclose(I, 3 * Is)
