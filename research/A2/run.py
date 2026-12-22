"""One restartable file per nominal period. Only accepted states are checkpointed."""

import sys, json
from pathlib import Path
import numpy as np
from model import Wing
from wing import drive
import hashlib, os, time, traceback, platform, scipy, triangle
from concurrent.futures import ProcessPoolExecutor


def ramp(t, f):
    z = t * f
    if z >= 2:
        return (z - 1) * 2 * np.pi, 2 * np.pi * f
    a = z / 2
    return 4 * np.pi * (a**3 - 0.5 * a**4), 2 * np.pi * f * (3 * a * a - 2 * a**3)


def store(path, **data):
    p = path.with_suffix(".part")
    with p.open("wb") as file:
        np.savez(file, **data)
    p.replace(path)


def case(job):
    out, c, f, h, N, beats, skin, fixed, T, sine = job
    c = dict(c, T=T)
    name = (
        f"{c['label']}_{f}_{h}_{N}_{T}"
        + ("_mass" if not skin else "")
        + ("_clamp" if fixed else "")
        + ("_sin" if sine else "")
    )
    d = Path(out) / name
    d.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        json.dumps(
            [
                c,
                f,
                h,
                N,
                skin,
                fixed,
                sine,
                platform.python_version(),
                np.__version__,
                scipy.__version__,
                triangle.__version__,
            ],
            sort_keys=True,
        ).encode()
        + b"".join(
            Path(file).read_bytes()
            for file in ["model.py", "layout.py", "kernel.cpp", "bending.py", "run.py"]
        )
    ).hexdigest()
    path = d / "mesh.npz"
    dt = 1 / f / N
    w = Wing(c, h / 1000, skin, fixed)
    if path.exists():
        with np.load(path) as z:
            if str(z["key"]) != key:
                raise ValueError("use new output folder for revised inputs " + name)
    else:
        err = w.equilibrate()
        g, K, o = w.system(w.x, w.r)
        hz, phi = w.modes()
        store(
            path,
            c=json.dumps(c),
            key=key,
            dt=dt,
            N=N,
            f=f,
            h=h,
            skin=skin,
            fixed=fixed,
            X=w.X,
            e=w.e,
            tr=w.tr,
            props=w.props,
            area=w.area,
            group=w.group,
            roots=w.roots,
            joints=w.joints,
            M=w.M,
            free=w.free,
            hz=hz,
            modes=phi,
            base=o["U"],
            pre=o["film"] if skin else [],
            err=err,
            **w.save(),
        )
    for k in range(beats):
        end = d / f"{k+1:02}.npz"
        if end.exists():
            continue
        with np.load(path if k == 0 else d / f"{k:02}.npz") as z:
            w.restore({key: z[key] for key in w.save()})
        data = {}
        start = time.perf_counter()
        for j in range(N):
            q, omega = ramp((k * N + j + 1) * dt, f)
            beta, rate, _ = drive(c, q, omega)
            if sine:
                amp = drive(c, np.pi / 2)[0]
                beta = amp * np.sin(q)
                rate = amp * omega * np.cos(q)
            t = time.perf_counter()
            try:
                o = w.step(dt, beta)
            except Exception as exc:
                store(d / "failed.npz", step=j, beat=k + 1, **w.save())
                print("FAILED", name, k + 1, j, str(exc), flush=True)
                return False
            cost = time.perf_counter() - t
            o.update(q=q, rate=rate, cost=cost, Xt=w.x, V=w.vel, rotation=w.r)
            if not skin:
                o.pop("film")
            for tag, v in o.items():
                a = np.asarray(v)
                if tag not in data:
                    data[tag] = np.empty((N, *a.shape), dtype=np.float64)
                data[tag][j] = a
        store(end, **data, **w.save())
        print(
            name,
            k + 1,
            round(time.perf_counter() - start, 3),
            data["iter"].max(),
            data["err"].max(),
            flush=True,
        )
    return True


def jobs(config, out, selection, beats=10):
    for label in ["W4", "W5"]:
        c = json.load(open(Path(config) / (label + ".json")))

        def job(f=5, h=55, N=360, T=10, skin=True, fixed=False, sine=False):
            return (out, c, f, h, N, beats, skin, fixed, T, sine)

        if selection == "mass":
            yield job(skin=False)
        if selection == "base":
            for f in [4, 5, 6]:
                yield job(f)
            yield job(h=80)
            yield job(h=40)
            yield job(N=720)
        if selection == "extra":
            yield job(fixed=True)
            yield job(T=3)
            yield job(T=20)
            yield job(sine=True)
            yield job(f=6, N=720)
            yield job(f=4, N=720)
        if selection == "demo":
            yield job(N=240, h=65, T=c["T"])


if __name__ == "__main__":
    tasks = list(jobs(*sys.argv[1:4], int(sys.argv[4]) if len(sys.argv) > 4 else 10))
    with ProcessPoolExecutor(min(len(tasks), int(os.getenv("WORKERS", 12)))) as pool:
        passed = list(pool.map(case, tasks))
    if not all(passed):
        sys.exit(1)
