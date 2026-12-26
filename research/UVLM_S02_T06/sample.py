"""Read one user-supplied numerical archive. Never writes to the input."""

import argparse
from types import SimpleNamespace
import numpy as np
from inflow import bands, bound, evaluate, observables
from tiles import install


def sample(data, index, cuts):
    c = SimpleNamespace(
        **{k: data[k].item() for k in ("nc", "ns", "nu", "dt", "chord", "rho")},
        flow=data["flow"],
    )
    edge = data["edge"]
    if not 0 <= index < len(edge) or not 0 < cuts[0] < cuts[1] < cuts[2]:
        raise ValueError("check frame and age boundaries")
    points = np.asarray(data["points"], float)
    b = bound(data["corners"][index], data["gamma"][index], c)
    w = bands(edge, data["release"], index, c, cuts)
    parts = np.stack([evaluate(points, r, c) for r in (b, *w)])
    total = parts.sum(0) + c.flow
    if not np.isfinite(total).all():
        raise ArithmeticError("nonfinite probe")
    return dict(
        parts=parts,
        total=total,
        finite_history=parts[:-1].sum(0) + c.flow,
        fields=observables(total, data["vertical"], c.rho),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("frame", type=int)
    parser.add_argument("cuts", type=int, nargs=3)
    parser.add_argument("output")
    args = parser.parse_args()
    install()
    with np.load(args.input, allow_pickle=False) as data:
        result = sample(data, args.frame, args.cuts)
    with open(args.output, "xb") as output:
        np.savez(output, **result)
