"""Nonperiodic cold-start replay with the rolling prescribed-wake solver."""

import hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "private"
sys.path.insert(0, str(BASE.parent / "A3_1a"))
from run import budget, stamp, write
from replay import (
    S,
    np,
    check,
    peak,
    norm,
    aero,
    mapped,
    geometry,
    wake,
    solve,
    validate,
)
from read import frame


def window(z, start, end):
    ix = np.flatnonzero((z["step"] >= start) & (z["step"] <= end))
    if not np.array_equal(z["step"][ix], np.arange(start, end + 1)) or not np.all(
        np.diff(ix) == 1
    ):
        raise ValueError("missing or unordered layers")
    if not z["valid"][ix].all() or z["flags"][ix, 2].any():
        raise ValueError("unaccepted layer")
    return {
        **z,
        **{
            key: z[key][ix]
            for key in "step t q beta x v P0 P1 V0 V1 valid flags context".split()
        },
    }


def load(cfg, name, start):
    path, digest = cfg["packages"][name]
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(path)
    with np.load(path) as f:
        z = window(dict(f), start, cfg["end"])
    c = S(**cfg)
    c.flow = np.asarray(c.flow, float)
    c.dt = float(z["dt"])
    c.chord = c.reference["chord"]
    check(c.dt - c.reference["dt"])
    check(c.dt * c.frequency * c.period - 1)
    check(z["flowG"] - c.flow)
    check(z["CG"])
    check(z["t"] - z["step"] * c.dt)
    check(
        z["q"] / (2 * np.pi)
        - np.round(z["q"][0] / (2 * np.pi))
        - np.arange(len(z["q"])) / c.period
    )
    assert (c.ns, c.nc) == (z["ns"], z["nc"]) and not z["context"].any()
    for key in "PV":
        check(
            z[key + "0"].reshape(-1, c.ns + 1, 3) * [1, -1, 1]
            - z[key + "1"].reshape(-1, c.ns + 1, 3)[:, ::-1]
        )
    for side in range(2):
        for i in range(len(z["step"])):
            frame(z, i, side, i == 0)
    return c, z


def run(c, z, case, out, start, monitor=budget):
    rng = np.random.default_rng(57)
    c.seed = False
    steps = len(z["step"])
    # The legacy validator indexes modulo its period. Use the entire array
    # length so every index, including the final one, is unchanged.
    audit = S(**{**vars(c), "period": steps})
    n = 2 * c.nc * c.ns
    data = {}
    for name, shape in dict(
        corners=(4, n, 3),
        gamma=(n,),
        forces=(n, 5, 3),
        release=(2, c.ns),
        edge=(2, c.ns + 1, 3),
        induced=(3, 3),
    ).items():
        data[name] = np.lib.format.open_memmap(
            out / (name + ".npy"), mode="w+", dtype="float64", shape=(steps, *shape)
        )
    old = None
    last = np.zeros(n)
    grid = np.empty((2, 1, c.ns + 1, 3))
    grid.fill(0)
    with (
        (out / "steps.csv").open("x") as stream,
        (out / "components.csv").open("x") as parts,
    ):
        for k in range(steps):
            tick = time.monotonic()
            if k % 50 == 0:
                print("begin", case, k, stamp(), flush=True)
            d = monitor(start)
            j = k
            h = k - 1 if k else 0

            def pair(key, i):
                return np.stack([z[key + str(side)][i] for side in range(2)])

            x = pair("P", j)
            y = pair("P", h)
            s = geometry(x, y, c, k == 0)
            velocity = np.concatenate(
                [mapped(u, v, c, k == 0, 0) for u, v in zip(pair("V", j), pair("V", h))]
            ).transpose(1, 0, 2)
            if not k:
                old = s.points.copy()
            d.update(
                minArea=s._panel_areas.min(),
                minSegment=norm(s.corners - np.roll(s.corners, 1, axis=0)).min(),
            )
            if min(d["minArea"], d["minSegment"]) <= aero.EPS:
                raise ArithmeticError(k)
            data["edge"][k] = s.edge
            if k:
                grid = np.concatenate(
                    [
                        s.edge[:, None],
                        (grid if k > 1 else s.edge[:, None]) + c.dt * c.flow,
                    ],
                    1,
                )
            w = wake(grid, data["release"], k, c)
            if k:
                idx = np.arange(k, -1, -1)
                geom = (
                    data["edge"][idx.clip(1)].transpose(1, 0, 2, 3)
                    + (k - idx)[None, :, None, None] * c.dt * c.flow
                )
                gap = peak(geom - grid)
                check(gap)
                transfer = peak(
                    w[1].reshape(2, k, c.ns)
                    - data["gamma"][:k][::-1]
                    .reshape(k, 2, c.nc, c.ns)[:, :, -1]
                    .transpose(1, 0, 2)
                )
                check(transfer, 0)
                check(
                    w[3].reshape(2, k, c.ns) - np.arange(1, k + 1)[None, :, None] * c.dt
                )
                length = norm(np.array(w[0]) - np.roll(w[0], -1, axis=0))
                radius = np.sqrt(
                    np.maximum(w[2].T, aero.CORE_FRACTION * length) ** 2
                    + aero.FOUR_LAMB * (c.nu + aero.SQUIRE * abs(w[1])) * w[3]
                )
                d.update(
                    gridGap=gap,
                    transfer=transfer,
                    oldest=w[3].max(),
                    minCore=radius.min(),
                    maxCore=radius.max(),
                    wakeMirror=peak(grid[0] * [1, -1, 1] - grid[1, :, ::-1]),
                )
            else:
                d.update(
                    gridGap=0, transfer=0, oldest=0, minCore=0, maxCore=0, wakeMirror=0
                )
            check(d["wakeMirror"])
            solve(s, k, c, old, last, velocity, w)
            d.update(validate(s, audit, z, k, old, velocity, rng))
            last = s.gamma.copy()
            old = s.points.copy()
            for name, val in zip(
                data,
                [
                    s.corners,
                    s.gamma,
                    s.F,
                    last[s.te].reshape(2, c.ns),
                    s.edge,
                    s.samples,
                ],
            ):
                data[name][k] = val
            for l in range(5):
                f = s.F[:, l]
                write(
                    parts,
                    dict(
                        step=k,
                        term=l,
                        **dict(
                            zip(
                                "Fx Fy Fz Mx My Mz".split(),
                                [*f.sum(0), *np.cross(s.points[l], f).sum(0)],
                            )
                        ),
                        power=(velocity[l] * f).sum(),
                    ),
                )
            if not np.isfinite(list(d.values())).all():
                raise FloatingPointError(k)
            write(
                stream,
                dict(
                    step=k,
                    phase=k % c.period,
                    source=z["step"][j],
                    q=z["q"][j],
                    beta=z["beta"][j],
                    sourceTime=z["t"][j],
                    time=k * c.dt,
                    stamp=stamp(),
                    seconds=time.monotonic() - tick,
                    **d,
                ),
            )
            if k % c.period == 0 or k == 1:
                for v in data.values():
                    v.flush()
                print(case, k, stamp(), round(time.monotonic() - start, 2), flush=True)


def worker(task):
    name, start, out = task
    with (out / "run.log").open("x") as stream:
        import contextlib, traceback

        with contextlib.redirect_stdout(stream):
            try:
                t = time.monotonic()
                c, z = load(json.loads((OUT / "config.json").read_text()), name, start)
                run(c, z, out.name, out, t)
                print("finished", stamp(), time.monotonic() - t)
            except BaseException:
                traceback.print_exc(file=stream)
                raise


if __name__ == "__main__":
    import multiprocessing, numba

    cfg = json.loads((OUT / "config.json").read_text())
    assert numba.get_num_threads() == cfg["threads"]
    jobs = [
        (n, s, OUT / (n + "-" + tag))
        for tag, s in zip("FS", cfg["start"], strict=True)
        for n in cfg["packages"]
    ]
    for _, _, d in jobs:
        d.mkdir()
    with ProcessPoolExecutor(
        cfg["workers"], mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        list(pool.map(worker, jobs))
