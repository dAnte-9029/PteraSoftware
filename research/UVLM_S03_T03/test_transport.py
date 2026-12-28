"""Run with python -B -m unittest test_transport and PyTorch 2.x."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("requires PyTorch") from exc

from transport import derivatives, frame, retwist


class TransportTest(unittest.TestCase):
    def test_rigid(self):
        eye = torch.eye(3, dtype=torch.double)
        x, y, z = eye
        s = torch.stack([y, z])
        c = x.expand_as(s)
        base = s, c, c + s
        donor = s, torch.linalg.cross(s, c), c
        chord, offset = retwist(base, donor, x)
        torch.testing.assert_close(chord, donor[1])
        torch.testing.assert_close(offset, chord + s)
        rot = eye.roll(1, 0)
        moved = retwist(tuple(v @ rot for v in base),
                        tuple(v @ rot for v in donor), x @ rot)
        torch.testing.assert_close(moved[1], offset @ rot)
        with self.assertRaises(ValueError):
            frame(torch.stack([y, -y]), c, x)

    def test_spin(self):
        x, y, z = torch.eye(3, dtype=torch.double)
        s = y[None]

        def motion(angle):
            c = x * angle.cos() - z * angle.sin()
            return retwist((s, x[None], z[None]), (s, c[None], s), x)[0]

        zero = torch.tensor(0., dtype=x.dtype)
        _, v, a = derivatives(motion, zero, zero + 2, zero + 3)
        torch.testing.assert_close(v[0], -2 * z)
        torch.testing.assert_close(a[0], -4 * x - 3 * z)

    def test_oblique(self):
        x, y, z = torch.eye(3, dtype=torch.double)
        s = torch.stack([y, x + y + z])
        c = torch.stack([x + y, x - z])
        offset = c - s
        base = s, c, offset
        new, moved = retwist(base, base, x)
        torch.testing.assert_close(new, c)
        torch.testing.assert_close(moved, offset)
        _, zero, *_ = frame(s, c, x)
        torch.testing.assert_close(zero[1], x - (y + s[1] / 3**0.5) / (3**0.5 + 1))
