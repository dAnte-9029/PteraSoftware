"""Transactional prescribed motion. Snapshots are for trusted local storage."""
from dataclasses import replace
import hashlib
import pickle
import numpy as np


def ramp(u, fraction, gravity):
    s = np.clip(fraction, 0., 1.)
    return replace(u, gravity=gravity * s**3 * (10 - 15*s + 6*s*s))


def translate(u, boost, epoch):
    return replace(u, origin=u.origin + (u.time-epoch)*boost,
                   velocity=u.velocity+boost, wind=u.wind+boost)


def change_frame(state, boost, epoch):
    """All stored wake vertices are current inertial positions."""
    before = state.input
    state.input = translate(before, boost, epoch)
    for field in ('surface', 'points', 'grid'):
        getattr(state.history, field)[:] += state.input.origin - before.origin


class Window:
    def __init__(self, model, config, controls):
        self.model = model
        self.config = config
        self.controls = controls

    def key(self):
        m = self.model
        return hashlib.sha256(pickle.dumps((
            self.config, m.probes, m.port.T, m.port.origin,
            m.port.c.dt, m.port.c.ns, m.port.c.nc, m.wing.M,
            m.wing.free, m.wing.roots
        ), protocol=5)).digest()

    def snapshot(self):
        return self.key(), pickle.dumps((self.controls, self.model.snapshot()), protocol=5)

    def restore(self, saved):
        key, blob = saved
        if key != self.key():
            raise ValueError("configuration or probe mismatch")
        controls, state = pickle.loads(blob)
        self.model.restore(state)
        self.controls = controls

    def advance(self, u, controls, accept=lambda y: True):
        saved = self.snapshot()
        n = len(self.model.state.history.release)
        try:
            y = self.model.step(u)
            if len(self.model.state.history.release) != n+1:
                raise ArithmeticError("wake count")
            if accept(y):
                self.controls = controls
            else:
                self.restore(saved)
            return y
        except Exception:
            self.restore(saved)
            raise
