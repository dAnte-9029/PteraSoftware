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
