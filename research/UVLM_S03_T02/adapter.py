"""Adapter for the prescribed Window, candidate ledger and paired Stepper."""

from hashlib import sha256
import pickle
from unittest.mock import patch

import numpy as np
import stepper
from candidate import evaluate

from coupled import applied, endpoint


def fingerprint(blob):
    """Hash typed values independently of pickle memoization and strides."""
    digest = sha256()

    def visit(value):
        digest.update(type(value).__qualname__.encode() + b"\0")
        if isinstance(value, np.ndarray):
            digest.update(repr((value.dtype.str, value.shape)).encode())
            digest.update(value.tobytes())
        elif isinstance(value, dict):
            visit(tuple(sorted(value.items())))
        elif isinstance(value, (list, tuple)):
            digest.update(str(len(value)).encode() + b":")
            for element in value:
                visit(element)
        elif hasattr(value, "__dict__"):
            visit(vars(value))
        else:
            digest.update(pickle.dumps(value, protocol=5))

    visit(pickle.loads(blob))
    return digest.digest()


class Pair:
    def __init__(self, window, config, old, command, wrench):
        self.window = window
        self.config = config
        self.old = old
        self.command = command
        self.wrench = np.asarray(wrench)

    def snapshot(self):
        m = self.window.model
        return self.window.snapshot(), m.probes.copy(), len(m.state.history.release)

    def restore(self, saved):
        snap, probes, n = saved
        self.window.model.probes = probes.copy()
        self.window.restore(snap)
        restored, _, count = self.snapshot()
        if (
            count != n
            or restored[0] != snap[0]
            or fingerprint(restored[1]) != fingerprint(snap[1])
        ):
            raise ArithmeticError("history rollback")

    def trial(self, x):
        m = self.window.model
        u = endpoint(self.old, m.state.input, self.command, x, m.port.c.dt)
        original = stepper.material
        final = None

        def collect(port, side, motion, flow, nodes, audit):
            nonlocal final
            if side == 1:
                final = flow if audit and motion is u else None
            return original(port, side, motion, flow, nodes, audit)

        # Process-local hook, with no shared force cache between trials.
        n = len(m.state.history.release)
        with patch.object(stepper, "material", collect):
            result = m.step(u)
        h = m.state.history
        if (
            final is None
            or final.points is not h.points
            or final.gamma is not h.gamma
            or len(h.release) != n + 1
            or result["constrained"]
            or not result["valid"]
            or not result["residual"] < 1e-7
        ):
            raise ArithmeticError("incomplete subsolve")
        points = h.points.transpose(1, 0, 2).reshape(-1, 3)
        raw = evaluate(m, self.config, u, result, points, final.F.reshape(-1, 3))
        given = (self.wrench.reshape(2, 3) @ u.R).ravel()
        w = result["wing"]
        out = applied(
            raw,
            given,
            u.velocity @ u.R,
            u.omega,
            w["airPower"].sum(),
            w["drivePower"].sum(),
            u.gravity @ u.R,
        )
        return dict(out, result=result, F=final.F, corners=final.corners)
