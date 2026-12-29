# Offline reductions

Run `python -m unittest discover -s .` here with NumPy and SciPy.
All examples are synthetic. Use consistent units and right-handed coordinates.
Supply a single common time interval and an increasing, unwrapped phase in
turns to the sector integrator. It clips at crossings by linear interpolation
and returns duration and signed area in cyclic order. No periodic completion
is applied. The interval routine returns boundary values for a strict
inequality. Test endpoints separately when intersecting constraints.
