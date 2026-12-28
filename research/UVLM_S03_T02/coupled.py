"""Implicit rigid motion with transactional subsolves. SI, body angular rates."""

from dataclasses import replace
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation


def endpoint(old, now, command, x, dt):
    """BDF2 in translation and successive body rotation increments."""
    if (
        dt <= 0
        or max(abs(now.time - old.time - dt), abs(command.time - now.time - dt)) > 1e-10
    ):
        raise ValueError("inconsistent clock")

    def advance(a, b, derivative):
        return b + ((b - a) + 2 * dt * derivative) / 3

    velocity = advance(old.velocity, now.velocity, x[:3])
    omega = advance(old.omega, now.omega, x[3:])
    prior = Rotation.from_matrix(old.R.T @ now.R).as_rotvec()
    turn = (prior + 2 * dt * omega) / 3
    return replace(
        command,
        origin=advance(old.origin, now.origin, velocity),
        velocity=velocity,
        omega=omega,
        R=now.R @ Rotation.from_rotvec(turn).as_matrix(),
        acceleration=x[:3].copy(),
        alpha=x[3:].copy(),
    )


def applied(ledger, given, velocity, omega, air, drive, gravity):
    """Replace inverse-dynamics outputs with actual body-axis loads about O."""
    external = ledger["gravity"] + ledger["wing"] + ledger["drag"]
    on_body = ledger["drag"] + ledger["tail"].sum(0) + given
    p = ledger["momentum"][:3]
    rhs = external + ledger["tail"].sum(0) + given
    rhs[3:] -= np.cross(velocity, p)
    return dict(
        ledger,
        applied=given,
        derivative=rhs,
        power=on_body @ np.r_[velocity, omega] + p @ gravity + air + drive,
        residual_body=ledger["support"] - given,
        residual_all=ledger["independent"] - given,
    )


def solve(system, guess, tangent, trace, tol=1e-6, limit=16, commit=True):
    """Broyden iteration. Each trial advances a private working state.

    The caller's tangent maps physical acceleration to body wrench.
    snapshot/restore include all mutable histories and callback state.
    Only a converged, validated trial may survive return.
    """
    if not 0 < tol <= 1e-5:
        raise ValueError("tolerance")
    saved = system.snapshot()
    keep = False
    xs = np.array([1.0] * 3 + [10.0] * 3)
    fs = np.array([1.0] * 3 + [0.1] * 3)
    x = np.asarray(guess) / xs
    J = tangent * xs / fs[:, None]
    previous = None
    try:
        for i in range(limit):
            if i:
                system.restore(saved)
            start = monotonic()
            out = system.trial(x * xs)
            r, q = out["residual_body"], out["residual_all"]
            if r.shape != (6,) or q.shape != (6,) or not np.isfinite([r, q]).all():
                raise ArithmeticError("invalid residual")
            f = r / fs
            if previous is not None:
                dx, df = x - previous[0], f - previous[1]
                if dx @ dx > 1e-20:
                    J += np.outer(df - J @ dx, dx) / (dx @ dx)
            cond = np.linalg.cond(J)
            if not cond < 1e10:
                raise ArithmeticError("ill-conditioned tangent")
            delta = np.linalg.solve(J, -f)
            trace.append(
                dict(
                    x=x * xs,
                    residual=r.copy(),
                    independent=q.copy(),
                    correction=delta * xs,
                    condition=cond,
                    seconds=monotonic() - start,
                )
            )
            if np.max(abs(r)) <= tol:
                if np.max(abs(q - r)) > 4e-5 or np.max(abs(q)) > 5e-5:
                    raise ArithmeticError("independent balance")
                keep = commit
                return out, J * fs[:, None] / xs
            previous = x, f
            x = x + delta
        raise ArithmeticError("outer iteration limit")
    finally:
        if not keep:
            system.restore(saved)
