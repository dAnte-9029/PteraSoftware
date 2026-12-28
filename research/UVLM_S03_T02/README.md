# Implicit base and wing step

The synthetic tests need NumPy and SciPy. Run `python -m unittest -v test_coupled` in this directory. The optional adapter uses the paired Stepper and the prescribed Window and candidate ledger in the preceding research modules. Use their existing import paths. No case data are included.

`endpoint(old, now, command, x, dt)` expects two consecutive accepted inputs. The new command supplies the clock, drive and inertial environment. The solver computes all motion fields. The first three unknowns are inertial linear acceleration at the moving origin. The last three are angular acceleration in body components. Translation uses constant-step BDF2. Orientation uses the same coefficients on successive relative rotation vectors, composed on the right. Use small rotation increments and retain the true preceding interval across a force jump.

`Pair(window, config, old, command, wrench)` takes a force at the moving origin and a free couple, both expressed in inertial axes. Use six zeros for release. Controls are locked. Bind the ledger configuration and input identity into the Window configuration before taking a snapshot. Keep each solve in its own process. The material hook temporarily intercepts a module function and checks the final flow arrays against the submitted history. Use only trusted local snapshots.

`solve(pair, guess, tangent, trace)` returns the accepted ledger and a reusable tangent. Initialize the tangent from the rigid wrench derivative with respect to the six unknowns. Broyden updates act on scaled variables. Each entry in the caller's trace includes both SI residuals, acceleration, estimated remaining correction, scaled condition number and trial time. A failed trial raises and restores the starting state. Setting `commit=False` restores even after convergence. Archive both motion layers, the window snapshot, solver settings and the predictor for restart.

The body residual uses current root reactions. The independent residual uses the moving masses and panel forces. Both are in body components about the same origin. Inverse loads are retained for diagnostics. The momentum rate includes moving-origin transport, and power uses only the applied wrench plus environmental and drive work. Structural loss is an energy increment to account for separately. Check conservation and step sensitivity before interpreting any response.

## Restart and audit

For a free step, pass only a prescribed drive, clock and inertial environment through the command. The synthetic tests replace every future motion field with nonfinite values and check that the result is unchanged. They also reject a disagreement between the two balance paths after a successful step and verify that the accepted layer survives.

Validate a restart against the archived configuration, time grid, both wings' velocity histories, circulation and full wake before advancing. Checkpoint after acceptance. Store trace data separately from physical history. The typed state fingerprint checks numerical rollback and does not authenticate a file.

For an independent impulse check, express forces and moments in a common inertial frame. Add the cross product of the origin position and force to each moment to refer it to a fixed point. Apply the same shift to angular momentum using linear momentum. For a moving origin subtract the cross product of its velocity and total linear momentum from the moment. Integrate actual applied loads, including the release condition at the left boundary. Report endpoint quadrature errors separately from algebraic residuals.
