"""Independent cases, atomic checkpoint per model and input."""

import os, sys, json, time, hashlib, platform, scipy, triangle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from fem import solve


def case(args):
    path, c, h, s, nm, key = args
    t = time.perf_counter()
    if path.exists():
        with np.load(path) as data:
            if str(data["key"]) == key:
                return "cached " + path.stem
    info, fields = solve(c, h, s, nm)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, **fields, key=key, config=json.dumps(c), summary=json.dumps(info)
        )
    tmp.replace(path)
    return f'{path.stem} {time.perf_counter()-t:.3f}s {info["hz"][:4]}'


def batch(jobs, width):
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=width) as pool:
        for r in pool.map(case, jobs):
            print(r, flush=True)
    print("workers", width, "elapsed", time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    c = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    version = str(
        (
            platform.python_version(),
            np.__version__,
            scipy.__version__,
            triangle.__version__,
        )
    ).encode() + b"".join(
        Path(f).read_bytes() for f in ("wing.py", "fem.py", "joints.py")
    )

    def job(name, h=0.02, s=3, nm=16, **kw):
        params = [c | kw, h, s, nm]
        key = hashlib.sha256(version + json.dumps(params).encode()).hexdigest()
        return out / (name + ".npz"), *params, key

    if "bench" in sys.argv:
        for w in (1, 2, 4, 8):
            batch(
                [
                    job(
                        f"bench{w}_{j}",
                        0.026,
                        T=c["T"] * (0.65 + 0.025 * j + 0.001 * w),
                    )
                    for j in range(16)
                ],
                w,
            )
    jobs = [
        job(f"S{s}_{h}", h / 1000, s) for h in [40, 25, 20, 15, 10] for s in [1, 2, 3]
    ]
    for k in ("E", "G", "T", "floor", "mount", "tape", "joint", "cloth"):
        for r in [0.5, 2.0]:
            jobs.append(job(k + str(r), **{k: c[k] * r}))
    jobs.extend(
        [
            job("raw", floor=-1e6),
            job("soft", floor=0.005),
            job("hard", floor=0.5),
            job("ortho", C=(np.array(c["C"]) * [1, 0.5, 0.4]).tolist()),
            job("rich", nm=48),
        ]
    )
    springs = [job("spring" + str(k), spring=k) for k in (0.1, 1.0, 10.0, 1e6)]
    jobs = springs if "springs" in sys.argv else jobs + springs
    batch(jobs, int(os.getenv("WORKERS", 6)))
