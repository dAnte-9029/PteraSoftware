"""Compare signed estimates on two grids using absolute error scales."""

from itertools import product
from math import isfinite


def grade(coarse, fine, uncertainty):
    """Return the strongest strict threshold cleared on both grids."""
    if not all(map(isfinite, (coarse, fine, uncertainty))) or uncertainty < 0:
        raise ValueError("Expected finite estimates and a nonnegative error")
    if (coarse > 0) != (fine > 0):
        return 0
    size = min(abs(coarse), abs(fine))
    return 10 if size > 10 * uncertainty else 3 if size > 3 * uncertainty else 0


def ratio_pair(numerator, denominator):
    """Each argument holds coarse, fine and a shared absolute error.

    Return both ratios and the largest of the grid difference and the
    excursions to the corners of each grid's rectangular error region.
    Return None if the denominator fails the direction check.
    """
    grade(*numerator)
    if not grade(*denominator):
        return None
    ratios = []
    error = 0.
    for n, d in zip(numerator[:2], denominator[:2]):
        center = n / d
        ratios.append(center)
        for i, j in product((-1, 1), repeat=2):
            corner = (n + i * numerator[2]) / (d + j * denominator[2])
            error = max(error, abs(corner - center))
    a, b = ratios
    return a, b, max(error, abs(a - b))
