"""Synthetic equal-step motion, quadrature, and corruption tests."""

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from motion_guard import audit_motion


def sample(t, x, speed, acceleration):
    axis = np.array([0.0, 1.0, 0.0])
    return SimpleNamespace(
        time=t,
        origin=x * axis,
        R=Rotation.from_rotvec(x * axis).as_matrix(),
        velocity=speed * axis,
        omega=speed * axis,
        acceleration=acceleration * axis,
        alpha=acceleration * axis,
    )


class MotionTest(unittest.TestCase):
    def test_analytic_ramp(self):
        # Integrate a ramp from rest and compare to the analytic integral.
        errors = []
        for count in (10, 20, 40):
            h = 0.1 / count
            old = sample(-h, 0, 0, 0)
            now = sample(0, 0, 0, 0)
            peak = 0
            for j in range(1, count + 1):
                t = j * h
                acc = 900 * t
                speed = (4 * now.omega[1] - old.omega[1] + 2 * h * acc) / 3
                x = (4 * now.origin[1] - old.origin[1] + 2 * h * speed) / 3
                end = sample(t, x, speed, acc)
                peak = max(peak, abs(audit_motion(old, now, end, h)[4]))
                old, now = now, end
            errors.append(abs(x - 150 * t**3))
            if count == 10:
                self.assertGreater(peak, 1e-5)
        self.assertTrue(np.all(np.array(errors[:-1]) > 3 * np.array(errors[1:])))

    def test_quadratic(self):
        # Cross the absolute rotation branch while relative turns stay small.
        states = [sample(t, np.pi + t + t**2, 1 + 2 * t, 2)
                  for t in (-0.01, 0, 0.01)]
        np.testing.assert_allclose(audit_motion(*states, 0.01), 0, atol=1e-14)

    def test_acceleration_onset(self):
        # Constant acceleration starts at a stationary endpoint.
        a = sample(-0.01, 0, 0, 0)
        b = sample(0, 0, 0, 0)
        c = sample(0.01, 0.002, 0.3, 45)
        defect = audit_motion(a, b, c, 0.01)
        self.assertAlmostEqual(defect[4], 0.0005)
        self.assertLess(abs(c.origin[1] - 0.5 * 30 * c.time**2), 0.001)

    def test_corruption(self):
        for attr, value in (
            ("time", 0.01001),
            ("origin", np.array([0, 0.0101, 0])),
            ("R", Rotation.from_rotvec([0, 0.0101, 0]).as_matrix()),
            ("alpha", np.ones(3)),
        ):
            with self.subTest(attr=attr):
                states = [sample(t, t, 1, 0) for t in (-0.01, 0, 0.01)]
                setattr(states[-1], attr, value)
                with self.assertRaises(ValueError):
                    audit_motion(*states, 0.01)

    def test_inherited_jump(self):
        # Internally consistent recursion with a corrupted previous layer.
        states = [sample(-0.01, -0.003, 0, 0), sample(0, 0, 0, 0),
                  sample(0.01, 0.001, 0, 0)]
        with self.assertRaisesRegex(ValueError, "unresolved"):
            audit_motion(*states, 0.01)
