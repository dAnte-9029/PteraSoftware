# Offline signal checks

Use `harmonic(time, signal, cycles)` on a single complete cycle with common
time bounds and an unwrapped phase reference in revolutions. The mean is
time weighted. The complex coefficient uses the negative exponential.
For a cosine with constant frequency, its argument gives the phase lead
in radians. Check amplitude resolution before interpreting phase.

`resolution(coarse, fine, *other_differences)` takes signed estimates and
optional differences in the same units. It returns the largest absolute
difference including the refinement change and two strict threshold flags.
Neither flag establishes physical accuracy. Omit the comparison when a
required estimate is unavailable.

Run the synthetic checks from this directory with
`python -m unittest test_diagnostics`. NumPy is required.

`endpoint_defect` checks one prescribed increment before advancing a
solver. Its output uses the same units as the supplied increment. A large
difference can indicate fast changes in the input rates. A rejected trial
alone does not establish the value of the converged motion.

## Equal-step pose audit

Run `python -m unittest discover` with NumPy and SciPy installed.
`motion_guard.audit_motion(old, now, end, step)` expects three validated
samples. Positions, velocities and accelerations use inertial axes.
Rotation matrices map body to inertial axes. Angular velocity and angular
acceleration use body axes. Times are in seconds, angles in radians and
distances in metres. Use the principal relative rotation vector.

For an increment d and endpoint rate v, define the signed error e as d
minus the trapezoidal integral. Equal-step BDF2 implies

    e[n] = e[n-1]/3 + step * (v[n] - 2*v[n-1] + v[n-2])/6

The returned six components retain the original quadrature diagnostic.
The audit checks the recurrence, derivative consistency and a separate
local envelope based on the maximum adjacent rate change. This envelope
assumes resolved rates. A large inherited error can fail it even if the
recurrence holds. Check sampling and the initial history independently.
Endpoint data cannot detect hidden full turns or prove continuous motion
between samples. Integration code must validate shapes, finiteness, proper
orientations and all other physical inputs before calling the audit.
Revert the entire trial on failure. Keep solver convergence checks separate.
