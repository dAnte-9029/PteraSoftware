"""One-shot CPU entry. Paths relative to repository root."""

from pathlib import Path
import os, json, csv, hashlib, time, traceback, datetime

BASE = Path(__file__).resolve().parent
OUT = BASE / "private" / "retry"
if __name__ == "__main__":
    cfg = json.loads((OUT / "config.json").read_text())
    for t in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMEXPR"):
        os.environ[t + "_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = str(cfg["threads"])
    os.environ["NUMBA_CACHE_DIR"] = str(OUT / "cache")
    os.environ["MPLCONFIGDIR"] = str(OUT / "mpl")
from replay import *
import numba
from read import frame


def stamp():
    return datetime.datetime.now().astimezone().isoformat()


def budget(start):
    zone = next(
        p.parent
        for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
        if p.read_text().strip() == "x86_pkg_temp"
    )
    since = time.monotonic()
    while True:
        now = time.monotonic()
        if now - start > 43140 or now - since > 600:
            raise TimeoutError("time or persistent pressure")
        temp = float((zone / "temp").read_text()) / 1000
        mem = (
            float(
                Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
            )
            / 2**20
        )
        load = os.getloadavg()[0]
        if temp < 92 and mem > 12 and load < 26:
            numba.set_num_threads(
                1 if temp >= 82 or load > 16 else min(3, numba.config.NUMBA_NUM_THREADS)
            )
            return dict(
                temp=temp,
                mem=mem,
                load=load,
                threads=numba.get_num_threads(),
                pause=now - since,
            )
        time.sleep(1)


def inputs(c):
    path = Path(c.input)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == c.sha256
    with np.load(path, allow_pickle=False) as f:
        z = dict(f)
    c.flow = np.asarray(c.flow, float)
    c.dt = float(z["dt"])
    assert (c.nc, c.ns) == (z["nc"], z["ns"])
    check(c.dt * c.frequency * c.period - 1)
    check(c.flow - z["flowG"])
    check(z["CG"])
    check(z["step"] - np.arange(c.period + 1))
    check(z["q"] - np.linspace(0, 2 * np.pi, c.period + 1))
    for name in ("x", "v", "P0", "P1", "V0", "V1"):
        check(z[name][0] - z[name][-1])
    for side in range(2):
        for i in range(c.period + 1):
            frame(z, i, side, i == 0)
    for key in "PV":
        check(
            z[key + "0"].reshape(-1, c.ns + 1, 3) * [1, -1, 1]
            - z[key + "1"].reshape(-1, c.ns + 1, 3)[:, ::-1]
        )
    a, b, d = z["X"][z["tr"]].transpose(1, 0, 2)
    c.area = norm(np.cross(b - a, d - a)).sum()
    c.span = np.ptp(z["X"][:, 0])
    c.chord = c.area / (2 * c.span)
    return z


def write(stream, row):
    writer = csv.DictWriter(stream, row.keys())
    if not stream.tell():
        writer.writeheader()
    writer.writerow(row)
    stream.flush()


def run(c, z, case, out, start, monitor=budget):
    rng = np.random.default_rng(57)
    c.seed = bool(case)
    steps = c.beats[case] * c.period + 1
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
            j = k % c.period
            h = (k - 1) % c.period if k else 0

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
            d.update(validate(s, c, z, k, old, velocity, rng))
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
                    phase=j,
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


def main():
    start = time.monotonic()
    c = S(**cfg)
    for i in range(len(c.beats)):
        (OUT / str(i)).mkdir()
    z = inputs(c)
    (OUT / "reference.json").write_text(
        json.dumps(
            dict(
                start=stamp(),
                area=c.area,
                span=c.span,
                chord=c.chord,
                core=0.03 * c.chord,
                dt=c.dt,
                nu=c.nu,
                floor=aero.CORE_FRACTION,
                squire=aero.SQUIRE,
                lamb=aero.LAMB,
            )
        )
    )
    for i in range(len(c.beats)):
        run(c, z, i, OUT / str(i), start)
    print("finished", stamp(), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    with (OUT / "run.log").open("x") as log:
        sys.stdout = log
        try:
            main()
        except BaseException:
            traceback.print_exc(file=log)
            raise
        finally:
            sys.stdout = sys.__stdout__
