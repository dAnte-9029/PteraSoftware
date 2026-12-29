import unittest
import numpy as np
import offline as o


class Checks(unittest.TestCase):
    def test_support(self):
        aliases = {'x': 1, 'y': 1}
        self.assertFalse(o.allowed('y', aliases, {1}, (0, 1), {}))
        self.assertFalse(o.allowed('x', aliases, set(), (0, 1), {1: [(1, 2)]}))
        t = np.arange(4.)
        for x, limits, cut in [(t, (1, 4), 5), (t, (1, 2), 2),
                               (t[::-1], (1, 2), 3)]:
            with self.assertRaises(ValueError):
                o.bracket(t, x, limits, t+.1, cut)

    def test_phase(self):
        t = np.linspace(0, 1, 101)
        p = 2*np.pi*t
        y = 4+3*t+np.sin(p)
        close = lambda a,b: np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
        close(o.residual(t, 4+3*t), 0)
        close(o.residual(t, y)+4+3*t, y)
        self.assertLess(o.order_matrix(t, [p, 99*p])[2], 1e-11)
        def invariant(phase, delay):
            return (o.harmonic(t, phase, np.sin(p))
                    * o.harmonic(t, phase, np.cos(p-delay)).conjugate())
        close(invariant(p, 0), invariant(p+.7, 0))
        self.assertGreater(abs(invariant(p, .3)-invariant(p, 0)), .2)
        close(o.shape(t, t*0+2), [2,0,0,0])
        close(o.shape(t, 2*t+3), [4,1,2,0])
        close(o.shape(t, y)[1:], o.shape(t, y+1)[1:])
        self.assertGreater(o.shape(t, t*(1-t))[3], .16)
        close(o.shape(t, y+2*t)[3], o.shape(t, y)[3])

    def test_balance(self):
        t = np.linspace(0, 1, 1001)
        v = t[:, None]
        force = np.ones((len(t), 3))*[3,1,2]
        for rate in ([0,0,0], [1,2,-3]):
            dr = np.ones_like(force)*rate
            r = [2,-1,3]+v*dr
            for couple in (0, np.array([1,2,4])):
                m = np.cross(r, force)+couple
                result = o.moving_balance(t, r, dr, force*v, force*0, force, m)
                np.testing.assert_allclose(result, np.cross(r[0]+dr[0]/2,force[0])
                                           +couple, atol=1e-11, rtol=0)
                np.testing.assert_allclose(result, o.moving_balance(
                    t,r,dr,force*v,force*0,force*0,m-np.cross(r,force)),atol=1e-11)

    def test_sets(self):
        observed = [np.zeros(2)]
        a, b = [np.ones(2)], [np.ones(2)*5]
        def feasible(x):
            return o.distance(x, observed, 1.) <= 1
        self.assertTrue(feasible(a) and feasible(a+b))
        self.assertGreater(o.distance(a,b,2.), 1)
        self.assertFalse(feasible(b) or feasible([-b[0]]))


if __name__ == '__main__':
    unittest.main()
