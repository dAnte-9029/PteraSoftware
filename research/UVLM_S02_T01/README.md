# Two-layer aerodynamic work

Offline reader for the paired continuous replay archive and its rigid reference.
Requires Python, NumPy, SciPy and pandas. No trajectory integration or flow solve.
Run from the repository root with an isolated interpreter.

```sh
python -m unittest -v research.UVLM_S02_T01.test_work
bash research/UVLM_S02_T01/reproduce.sh "$CONFIG" "$NEW_LOCAL_DIRECTORY"
```

Use only independently authorized and hash-verified inputs. Keep the configuration
and outputs local. The JSON keys are `archive` (continuous replay directory),
`source` (motion package directory), `suffix` (structural directory suffix),
`segments` (ordered complete cycle IDs) and `workers` (CPU process count).
The archive configuration supplies the paired labels, windows, rigid directory,
operating point and grid. Each window starts on a cycle boundary. The reader
takes only the last sample from its preceding segment. Use a fresh destination.

The air does positive work on the wing. For each time layer the prescribed
velocity is the angular velocity crossed with the actual hinge-relative position.
The remaining material velocity includes passive root motion. The archived
sinusoidal tangent law is differentiated analytically and checked against the
source rate. Each stencil acts on both velocities. A constant wind translation
contributes to position and moment only. The adjoint loads remain separate.

Series use SI and local span, aft, down coordinates for motion. Global force
uses aft, right, up. Wing indices follow the archive. A and B identify the
current and preceding layers. Q is conjugate to a mass-normalized coordinate.
P multiplies each Q by the projected velocity at its own layer. Modal signs
follow each input basis. The truncated residual includes finite-rotation effects.
Section, slide, negative-coefficient and spatial partitions overlap the modal
diagnostics. Do not sum across decompositions.

Cycle means and Fourier coefficients exclude the endpoint. Trapezoids include
it and split at linear zero crossings. Only power channels integrate to work.
Use phase.csv for screened phases in degrees, with complex coefficients in
beats.csv. Sensitivity scales describe measured changes. These projections
cannot establish closed-loop response or shaft power.
