# Matched histories on a fixed clock

These tools extend the previous incidence study. They compare two feedback
trajectories after their controls coincide. A separate prescribed-surface pair
tests how much difference can persist in the fluid alone. It has different
past motion from the feedback pair. Subtracting the two contrasts cannot
identify a structural share.

## Local environment

Run from this directory in the structural Python environment of the parent
study, with its native extensions and aerodynamic dependencies available.
Use a fresh ignored working directory for a new experiment. Keep the input
archive read-only. The CPU library can be built with the parent's flags.

```sh
mkdir -p private
source ../UVLM_S02_T04/env.sh
export PYTHONPATH="$PWD/../UVLM_S02_T04:$PYTHONPATH"
(cd ../UVLM_S02_T03 && sed 's|private/tiled.so|../UVLM_S02_T05/private/tiled.so|' build.sh | bash)
bash test.sh
```

The tests use manufactured signals and the project's synthetic example.
The following workflow requires independently supplied archives. No study
inputs or outputs are distributed here.

## Reference and forks

Use the T04 incidence, response, validation and flow-grid entry points from
this working directory. Establish each inflow from its own cold start.
Branch into prescribed and feedback runs at their shared boundary. Verify
the feedback repetition, local validity and history before choosing a fork.
Use separate interpreter processes for independent runs. Do not fork a
process after a threaded wake evaluation.

For the memory entry point, prepare a local JSON object with these fields.

| Field | Meaning |
|---|---|
| config, base, tag | T04 input JSON filename, directory of accepted checkpoint chains and case label |
| manifest | sha256sum list of immutable inputs, code and reference checkpoints with paths relative to this working directory |
| period, offset, duration | steps per reference cycle, whole feedback cycles before the fork and history duration in cycles |
| margin, amplitude | common time steps at either end and fractional peak frequency excursion |
| point | aft and upward displacement of the reporting point in metres |
| near, column | number of newest wake rows and one-based material column for local diagnostics |

The accepted chain must include the full history interval. Its end should
be the last published baseline step. Preserve the T04 input manifest at
`private/inputs.sha256` for checkpoint fingerprinting. Supply a comma-separated
CPU list in `CPUS` and the requested number of common future cycles in `N`.
Use the test mode first. A single process may execute the following commands
sequentially. Each interpreter uses one clock for the duration of a fork.

```sh
for branch in test hold change replay
do
    python memory.py private/job.json "$branch" "$N" "$CPUS" || exit 1
done
for branch in hold change replay
do
    python memory.py private/job.json "$branch" "$N" "$CPUS" check || exit 1
    python observe.py private/job.json "$branch" "$N" || exit 1
done
python contrast.py private/job.json private/scale.json private/reference.json "$N"
```

The scale file maps each output column to a pair of absolute engineering
tolerance and harmonic scale floor. The reference file maps output names to
independently measured waveform errors. The latter should include recovery
errors. Use common units and the same reporting point. A missing reference
leaves only the baseline drift as a numerical comparison. Only evaluate
phase for a sufficiently strong fundamental over a complete cycle.

## Conventions and interpretation

Time is in seconds and crank phase is unwrapped in radians. The pulse adds
a sine cubed to normalized frequency. Its analytic integral defines both
the varying crank phase and the evaluation time of the prescribed reference.
The reference interpolates translations and rotation vectors in a checked
local chart. At the knots it uses the stored states. Structural velocities
and accelerations follow the original backward differences. The aerodynamic
boundary uses successive point locations. Each fork retains its own full
release history. The near-row diagnostic leaves the actual wake intact.

In the aft, right, up frame, positive pitch moment is nose up. L and T are
wind-axis projections. The thrust field is negative body x force. MP is
the moment at the displaced fixed point. RX, RZ and RM are the symmetric
pair of constraint reactions acting on the body. Use these on a body
subsystem only. Positive power denotes aerodynamic consumption. For
prescribed motion the budget's root column contains total distributed
constraint work for one side. Only feedback runs yield physical support
reactions in this formulation. Use motion.csv for output comparisons.
The interval tables use right endpoints. Vector peaks are component maxima.

Continuation accepts a contiguous prefix with unchanged fingerprints.
A failed check requires inspection before any continuation. Review the
local geometry, exposure to large incidence, force transfer and time
resolution separately from any engineering threshold. This experiment
does not establish validity in free flight.
