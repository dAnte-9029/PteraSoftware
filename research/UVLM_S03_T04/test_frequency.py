import math
import unittest

from frequency import root_state, shaft


class FrequencyTests(unittest.TestCase):
    def test_signed_linkage(self):
        def linkage(x):
            return math.sin(x), math.cos(x), -math.sin(x)

        for sign in (-1, 1):
            for delta in (-0.5, 0.5):
                def state(t):
                    return root_state(linkage, t, 2, 1, delta, 0.1, sign)

                for t in (-1, 0, 0.6, 1, 2, 3):
                    dt = 1e-6
                    for k in (1, 2):
                        slope = (state(t + dt)[k] - state(t - dt)[k]) / (2 * dt)
                        self.assertAlmostEqual(slope, state(t)[k + 1], delta=1e-6)
                self.assertAlmostEqual(state(3)[0], 0.1 + sign * math.tau * (3 + 2 * delta))

    def test_invalid_duration(self):
        with self.assertRaises(ValueError):
            shaft(1, 0, 1, 0, 0)
