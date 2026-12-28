"""Synthetic rigid and algebraic subsolves, with no aircraft inputs."""

from dataclasses import dataclass, replace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from coupled import applied, endpoint, solve


@dataclass
class State:
    time: float
    origin: np.ndarray
    R: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    acceleration: np.ndarray
    alpha: np.ndarray


class Synthetic:
    def __init__(self):
        self.history = []
        self.offset = 0.0
        self.fail = False
        self.mass = np.diag([2.0, 2.0, 2.0, 0.25, 0.4, 0.5])
        self.target = np.arange(6.0) - 2

    def snapshot(self):
        return self.history.copy()

    def restore(self, saved):
        self.history = saved.copy()

    def trial(self, x):
        self.history.append(x.copy())
        if self.fail:
            raise ValueError("subsolve")
        r = self.mass @ (x - self.target)
        return dict(residual_body=r, residual_all=r + self.offset)


class TestMotion(unittest.TestCase):
    def test_screw(self):
        h = 0.03
        v = np.array([1.0, 2.0, 3.0])
        w = np.array([0.2, 0.4, -0.1])
        z = np.zeros(3)
        base = Rotation.from_rotvec(v).as_matrix()

        def exact(i):
            return State(
                i * h,
                i * h * v,
                base @ Rotation.from_rotvec(i * h * w).as_matrix(),
                v,
                w,
                z,
                z,
            )

        u = endpoint(
            exact(-1),
            exact(0),
            replace(exact(1), origin=z, R=np.eye(3)),
            np.zeros(6),
            h,
        )
        np.testing.assert_allclose(u.origin, h * v)
        np.testing.assert_allclose(u.R, exact(1).R)
        np.testing.assert_allclose(u.R.T @ u.R, np.eye(3), atol=1e-14)
        with self.assertRaises(ValueError):
            endpoint(exact(-1), exact(0), exact(2), np.zeros(6), h)

    def test_jump(self):
        z = np.zeros(3)
        u = State(0.0, z, np.eye(3), z, z, z, z)
        x = np.arange(6.0) + 1
        h = 0.01
        r = endpoint(replace(u, time=-h), u, replace(u, time=h), x, h)
        np.testing.assert_allclose(np.r_[r.velocity, r.omega], 2 * h * x / 3)
        np.testing.assert_allclose(r.origin, 4 * h * h * x[:3] / 9)

    def test_inverse(self):
        s = Synthetic()
        trace = []
        solve(s, np.ones(6), s.mass * 1.3, trace)
        self.assertGreater(len(trace), 1)
        self.assertEqual(len(s.history), 1)
        np.testing.assert_allclose(s.history[0], s.target, atol=1e-12)

    def test_command_cannot_prescribe_future_motion(self):
        z = np.zeros(3)
        now = State(0.0, z, np.eye(3), z, z, z, z)
        h = 0.01
        old = replace(now, time=-h)
        command = replace(now, time=h)
        bogus = np.full(3, np.nan)
        poisoned = State(h, bogus, np.full((3, 3), np.nan), bogus, bogus, bogus, bogus)
        x = np.arange(6.0)
        expected = endpoint(old, now, command, x, h)
        actual = endpoint(old, now, poisoned, x, h)
        for field, value in vars(expected).items():
            np.testing.assert_array_equal(getattr(actual, field), value)

    def test_failed_second_step_preserves_accepted_layer(self):
        s = Synthetic()
        _, tangent = solve(s, np.zeros(6), s.mass, [])
        accepted = s.history[0].copy()
        s.target = -accepted
        for offset in (np.nan, 4.1e-5):
            with self.subTest(offset=offset):
                s.offset = offset
                with self.assertRaises(ArithmeticError):
                    solve(s, accepted, tangent, [])
                self.assertEqual(len(s.history), 1)
                np.testing.assert_array_equal(s.history[0], accepted)

    def test_reject_and_failure(self):
        s = Synthetic()
        solve(s, np.ones(6), s.mass, [], commit=False)
        with self.assertRaises(ArithmeticError):
            solve(s, np.ones(6), s.mass, [], limit=1)
        with self.assertRaises(ArithmeticError):
            solve(s, np.ones(6), np.zeros((6, 6)), [])
        s.offset = 1.0e-3
        with self.assertRaises(ArithmeticError):
            solve(s, s.target, s.mass, [])
        s.fail = True
        with self.assertRaises(ValueError):
            solve(s, s.target, s.mass, [])
        self.assertFalse(s.history)

    def test_actual_wrench(self):
        z = np.zeros(6)
        v = np.array([0.0, 1.0, 0.0])
        ledger = dict(
            gravity=z,
            wing=z,
            drag=z,
            tail=z[None],
            support=z + 8,
            independent=z + 7,
            momentum=np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            power=100.0,
            derivative=z + 100.0,
        )
        y = applied(ledger, z, v, v, 0.0, 0.0, v)
        np.testing.assert_array_equal(y["derivative"], [0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
        self.assertEqual(y["power"], 0.0)
        y = applied(ledger, z + 1, v, v, 0.0, 0.0, v)
        self.assertEqual(y["power"], 2.0)
        np.testing.assert_array_equal(y["residual_all"], z + 6)


if __name__ == "__main__":
    unittest.main()
