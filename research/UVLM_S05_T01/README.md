# Offline signal and balance checks

Run `python -B test_offline.py` here with Python 3 and NumPy 2. No files or network inputs are needed.

Use monotonically increasing seconds and radians. Pass a complete identity map and closed intervals to the support checks. Phase residuals use normalized elapsed time. Harmonics use elapsed-time weighting. The order matrix accepts one angle array per order and reports the weakest direction after column normalization. A small singular value warns of ambiguity.

The angular readout returns the integral, the integral relative to the starting rate, the rate change and the area relative to the endpoint chord. Supply inertial vectors in consistent units for the moving-point balance. The arm points from the momentum reference to the force application point.

The finite-set distance enumerates complete alternatives with positive combined component tolerances. Keep shared assumptions fixed across both sets for each comparison. A distance above one separates those boxes only. The synthetic examples establish algebraic identities and exercise rejection paths.
