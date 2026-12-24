"""Small deterministic tests on synthetic motion only."""

from types import SimpleNamespace
import unittest
import tempfile
from pathlib import Path
import numpy as np
from metrics import adjacent, window, stats, wrap, align
from attribution import separate, split_wave
from local import strip, regions
from test_feedback import fixture
from chain import save
from fine import startup
from fluid import batch, pack
from replay import wake, aero
from tiles import install


class Study(unittest.TestCase):
    def test_zero_start(self):
        w, p, h = fixture()
        p.c.seed = False
        h.release = h.release[:0]
        s = startup(0, p.surface(w.x), h, p.c)
        self.assertEqual(np.max(abs(s.gamma)), 0)
        self.assertEqual(s.diag["normalRel"], 0)

    def test_prefix(self):
        from chain import prefix

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save(path / "1.npz", dict(step=1))
            prefix(path, 1, 3)
            save(path / "3.npz", dict(step=3))
            with self.assertRaises(RuntimeError):
                prefix(path, 1, 3)

    def test_phase_origin_and_wrap(self):
        t = np.linspace(0, 2 * np.pi, 101)
        a, b = [np.cos(t + np.radians(r)) for r in (179, -179)]
        self.assertAlmostEqual(stats(a, 0.01)["phase1"], 179)
        d = adjacent(a[1:], b[1:], "tip", 0.001)
        self.assertAlmostEqual(d["phase"], 2)
        self.assertAlmostEqual(wrap(-358), 2)
        self.assertTrue(np.isnan(adjacent(a[1:] * 0, b[1:], "tip", 0.001)["phase"]))
        u, v = align(a, a - 2 * np.pi, "rear")
        np.testing.assert_allclose(u, v, atol=1e-14)

    def test_consecutive(self):
        self.assertEqual(window([4, 0.6, 1, 0.4], 1.0), 4)
        self.assertIsNone(window([4, 0.6, 1, 0.4], 0.5))
        self.assertIsNone(window([1], 1.0))
        self.assertGreater(
            adjacent(np.ones(30) * 1.1, np.ones(30), "power", 1)["score"], 1
        )

    def test_strip_and_regions(self):
        c = SimpleNamespace(nc=2, ns=3)
        x = np.arange(48).reshape(2, 12, 2)
        r = strip(x, c)
        np.testing.assert_array_equal(r.sum(1), x.sum(1))
        np.testing.assert_array_equal(r[:, 0], x[:, [0, 3, 8, 11]].sum(1))
        labels = regions(np.array([0, 90, 180, 270]), np.array([2, 0, -2, 0]), 2)
        np.testing.assert_array_equal(labels, ["fastUp", "top", "fastDown", "bottom"])

    def test_decomposition(self):
        a = np.array([0.0, 1.0, 2.0])
        b = np.array([1.0, 2.0, 3.0])
        pieces = separate([(2 * a, a), (3 * b, b)])
        np.testing.assert_allclose(pieces.sum(-1), 3 * b - 2 * a)
        self.assertEqual(pieces[0, -1], 3)
        phase = np.arange(90) * 2 * np.pi / 90
        u = np.sin(phase)
        v = np.sin(phase + 0.7)
        size, timing, rest = split_wave(u, v).T
        np.testing.assert_allclose(timing, v - u, atol=1e-14)
        np.testing.assert_allclose(split_wave(u, 2 * u)[:, 0], u, atol=1e-14)

    def test_cold(self):
        w, p, h = fixture()
        p.c.seed = False
        w.x[:, 2] += 0.1 * w.x[:, 1]
        h.release = h.release[:0]
        s = startup(0, p.surface(w.x), h, p.c)
        self.assertLess(s.diag["normalRel"], 1e-8)
        self.assertEqual(s.diag["nativePower"], 0)

    def test_tiling(self):
        w, p, h = fixture()
        rng = np.random.default_rng(19)
        m = 71
        c = p.c
        grid = h.grid[:, 0:1] + np.arange(m + 1)[None, :, None, None] * c.dt * c.flow
        rings = wake(grid, rng.normal(size=(m, 2, c.ns)), m, c)
        packed, _ = pack(rings, c)
        x = rng.normal(size=(57, 3))
        b, g, r, t = rings
        u = aero.collapsed_velocities_from_ring_vortices(
            x, *b, g, r, np.zeros(3, np.int64), t, c.nu
        )
        install()
        np.testing.assert_allclose(batch(x, packed, 2), u, rtol=1e-10, atol=1e-10)

    def test_checkpoint_no_clobber(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "sample.npz"
            save(p, dict(v=1))
            with self.assertRaises(FileExistsError):
                save(p, dict(v=2))
            with np.load(p) as z:
                self.assertEqual(z["v"], 1)


if __name__ == "__main__":
    unittest.main()
