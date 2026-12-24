# Same-history feedback on a symmetric flexible wing

A local continuation tool for the A2 structural solver, A2_5 reference surface,
A3_1a/1b joint prescribed wake and T01 projection conventions. No operating
configuration or archived trajectories are distributed here. This implementation
assumes a fixed body, a stationary guide, no gravity, constant step and flow,
zero installation angle and a symmetric structural response. SI throughout.
Structural axes are span, aft and down. G is aft, right and up with a fixed origin.
Forces act on the wing. Hinge signals describe the support acting on one wing.

## Time layers

All accepted structural history stays fixed during Newton iterations. Translation
and left spatial rotation increments use the A2 BDF2 formula. A fresh pair of
wings uses the same material interpolation at every trial. The moving boundary
uses the point backward difference. For each native point

    p = A x + B x_old + G dt U
    anchor = (A+B) x
    offset = p - anchor

Here the matrix G is the wind stencil. A current force acts at the current
anchor with an additional free moment offset cross force. The extension is a
local rigid carrier for each trailing panel. For centered corner arms d, solve
sum((d.d) I - d dᵀ) alpha = moment. Distribute alpha cross d to the corners
and transpose the reference map. These forces have zero resultant, reproduce
the moment and do work at the least-squares angular velocity of the corners.
This is a modeling choice for distributing an eccentric load. The structural
force contains no previous-step force. With constant wind, point material
power minus actual structural power is the current force contracted with
B(v_old - v) minus carrier moment power. The offset includes wind transport.
The historical adjoint and its wind moment are audited separately.

The joint bound matrix is solved on both wings. The right wing receives only
its own five force terms. An approximate Newton tangent differentiates the
normal velocity through the circulation solve at fixed geometry and into the
unsteady term. Symmetry is used in this derivative. It adds no forcing.
The rolling wake includes every accepted row with its original strength and
age-dependent core. The SIMD kernel evaluates the native line formula. During
intermediate corrections distant induced velocities may be reused. The newest
rows, bound solution and loads are updated. Only iterations with a full fresh
wake evaluation and an unrelaxed free-equation residual below tolerance can pass.
The trace columns are maximum free residual, full refresh flag and maximum
nodal load change. A rejected attempt restores the structure and discards the
trial fluid state. The driver publishes a checkpoint after the geometry gates.

## Local use

From this directory activate the isolated A2 environment with its built
frame2 and contact extensions. The shell setup also imports the A0 solver
dependencies for the same CPython ABI. Use the parent revision of the project
and verify numerical library versions, allocation and input permissions first.
The code uses CPython with assertions enabled. Set WAKE_THREADS for the available
CPU allocation. No GPU is used.

```sh
source env.sh
bash build.sh
bash regress.sh
```

The synthetic tests use the public A1 tutorial. They exercise rigid work, a
bent and twisted grid, two layers, mirrored loads, unsteady circulation,
singularity rejection, a deliberately rejected Newton step and continuation
after serialization. For a local experiment create a private configuration.
Paths are relative to this directory unless stated otherwise.

* source is the approved package directory. Each label has an NPZ package
  and a structural directory formed by appending suffix to its label.
* archive contains the A3_1b config and label-F folders. rigid points to the
  archived cold rigid run. prior contains T01 label-F CSVs.
* body is the fixed triangle mesh relative to source. mount lists the excluded
  area-ranked component indices for the installation-only diagnostic.
* branch and end are original step indices separated by two complete periods.
  main maps labels to one-based primary modal indices. The structural segments
  must be aligned with period boundaries. Require at least three wake rows.
* Create private/inputs.sha256 from an exact list of authorized inputs and
  verify that list before use. It is fingerprinted along with the configuration,
  marching sources and binary. Keep separate output directories for each run.
  A resumed chain requires the original accepted archive and all intermediate
  step files. Never reuse a directory across input changes.

```sh
sha256sum -c private/inputs.sha256
python march.py "$CFG" "$LABEL" B "$BRANCH" "$SHORT_END" "$BRIDGE"
python march.py "$CFG" "$LABEL" B "$BEFORE_BOUNDARY" "$AFTER_BOUNDARY" "$CROSS"
python march.py "$CFG" "$LABEL" C "$BRANCH" "$CHECK_END" "$FEED"
# After each successful gate increase CHECK_END and continue in the same FEED.
python march.py "$CFG" "$LABEL" tight "$START" "$STOP" "$TIGHT" "$TOL" "$FEED"
python evidence.py "$CFG" "$LABEL" "$FEED" "$NEW_SUMMARY"
python compare_runs.py "$CFG" "$LABEL" "$NEW_SUMMARY" "$FEED" "$TIGHT" "$BRIDGE" "$CROSS"
```

Use B for a short unloaded continuation. Its step checks compare to stored
frames. C starts with the inherited sample, applies feedback from the next
step, and never uses later reference motions for marching. Use a contiguous
tight segment for a tolerance check. The evidence process runs two independent
readers after a completed pair. Review raw film and installation flags separately.
Geometry checks cover sampled poses and reference midpoints. They cannot certify
continuous collision clearance or hardware compatibility.

## Reading results

steps and audit contain per-step gates. A and C contain aligned signals.
waves reports left-closed sample statistics, complex harmonic amplitudes and
angles from the negative-exponent convention, and endpoint trapezoids.
Only power integrals represent work. phase uses a common amplitude floor
for paired comparisons. intervals separates switch-on from later changes.
Power, drive, shape, Q with A/B suffixes and modal P follow the two-wing
point convention. Projected P combines the products on their own time layers.
The residual after projection is a diagnostic. Modes never restrict the solve.
The material column is diagnostic for the unloaded state. received is the
actual one-wing structural power, zero through the branch. balance uses
right-endpoint work consistent with discrete equilibrium and includes a
trapezoid comparison. Loss is the A2 internal dissipation per step.
The two cycles support a transient numerical comparison only.
