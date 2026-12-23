from replay import *
import time


def regression(angle, seed):
    c = S(
        flow=np.array([3.0, 0.0, angle]),
        dt=0.012,
        rho=1.2,
        nu=1.5e-5,
        ns=3,
        nc=2,
        chord=0.4,
        seed=seed,
    )
    x = np.array(
        [
            [
                [i, y, 0.0]
                for i in np.linspace(0, 0.4, 3)
                for y in np.linspace(0.1, 0.9, 4)
            ]
        ]
    )
    x = np.concatenate([x, x.reshape(3, 4, 3)[:, ::-1].reshape(x.shape) * [1, -1, 1]])
    speed = x * [0, 0, 0] + [0, 0, 0.1 * seed]
    last = np.zeros(12)
    native_last = last.copy()
    release = np.empty((5, 2, 3))
    grid = np.empty((2, 1, 4, 3))
    old = None
    record = None
    errors = np.zeros(4)
    for k in range(5):
        y = x + speed * k * c.dt
        make = lambda: geometry(y, y - speed * c.dt, c, k == 0)
        s = make()
        ref = make()
        vel = np.broadcast_to(speed[0, 0], s.points.shape)
        previous = s.points if k == 0 else old.points
        if k:
            grid = np.concatenate(
                [s.edge[:, None], (grid if k > 1 else s.edge[:, None]) + c.dt * c.flow],
                1,
            )
            record = native_wake(old, ref, k - 1, c, record)
        data = wake(grid, release, k, c)
        if k:
            for a, b in zip(record, [*data[0], data[1], data[2][:, 0]]):
                check(a - b, 1e-12)
            data_ref = (
                record[:4],
                record[4],
                np.repeat(record[5][:, None], 4, 1),
                data[3],
            )
        else:
            data_ref = data
        solve(s, k, c, previous, last, vel, data)
        solve(ref, k, c, previous, native_last, vel, data_ref, True)
        e = [peak(getattr(s, t) - getattr(ref, t)) for t in ("gamma", "F", "f", "m")]
        errors = np.maximum(errors, e)
        check(errors, 1e-9)
        r = np.array([0.2, 0.03, 0.1])
        check(
            np.cross(s.points.transpose(1, 0, 2) - r, s.F).sum(1)
            - s.m
            + np.cross(r, s.f)
        )
        if angle == 0 and not seed:
            check(s.F, 1e-13)
        if angle and not seed:
            assert s.f[:, 2].sum() * angle > 0
        last = s.gamma
        native_last = ref.gamma
        release[k] = last[s.te].reshape(2, -1)
        old = ref
    print(angle, seed, errors)


if __name__ == "__main__":
    for a, v in [(0, False), (0.2, False), (-0.2, False), (0.0, True)]:
        start = time.monotonic()
        regression(a, v)
        print(time.monotonic() - start)


def pipeline():
    from run import run, budget
    from transfer import stencil
    import tempfile

    c = S(
        flow=np.array([3.0, 0.0, 0.0]),
        dt=0.012,
        rho=1.2,
        nu=1.5e-5,
        ns=3,
        nc=2,
        chord=0.4,
        period=8,
        beats=[2, 2],
    )
    x = np.array(
        [[i, y, 0.0] for i in np.linspace(0, 0.4, 3) for y in np.linspace(0.1, 0.9, 4)]
    )
    t = np.arange(c.period)[:, None, None] * 2 * np.pi / c.period
    z = dict(
        H=np.eye(len(x)),
        order=[np.arange(len(x)), np.arange(len(x)).reshape(3, 4)[:, ::-1].flatten()],
        rowToG=[np.eye(3), np.diag([1.0, -1.0, 1.0])],
        originG=np.zeros((2, 3)),
        x=x + np.sin(t) * [0, 0, 0.03],
        v=0 * x + np.cos(t) * [0, 0, 0.03] * 2 * np.pi / (c.dt * c.period),
    )
    for i in range(2):
        for key, var in [("P", "x"), ("V", "v")]:
            z[key + str(i)] = z[var][:, z["order"][i]] @ z["rowToG"][i]
        for first in (0, 1):
            for key, val in zip("ABG", stencil(z["H"][z["order"][i]], c.ns, first)):
                z[key + str(i) + str(first)] = val
    for case in range(2):
        with tempfile.TemporaryDirectory() as d:
            run(c, z, case, Path(d), time.monotonic(), lambda _: dict())


if __name__ == "__main__":
    pipeline()


def topology():
    ids = edge_ids(1, 2)
    nodes = np.array(
        [[i, h + j, 0.0] for h in (0, 5) for i in (0, 1) for j in range(3)]
    )
    nodes[:, 0] += 0.25
    b = list(nodes[ids[:, 0]].reshape(4, 4, 3))
    b[0][0, 2] = 2e-16
    p = np.array(
        [(u + v) / 2 for u, v in zip(b, b[1:] + b[:1])]
        + [nodes[[0, 1, 6, 7]] + [0.5, 0.5, 0.0]]
    )
    w = [np.empty((0, 3))] * 4
    assert proximity(p, b, w, 2) == (0, 0.001)
    for gap in (0.0, 1e-15):
        q = p.copy()
        q[4, 0] = p[0, 0] + [0, 0, gap]
        count, d = proximity(q, b, w, 2)
        assert count >= 2 and d < 1e-12
    b[0][0, 2] = 1e-5
    try:
        proximity(p, b, w, 2)
    except ArithmeticError:
        return
    raise AssertionError("inconsistent shared edge")


if __name__ == "__main__":
    topology()
