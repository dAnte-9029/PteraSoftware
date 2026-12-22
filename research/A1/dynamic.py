import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from interface import Stepper
from wing import drive


def transient(job):
    root, f, n, N = job
    path = root / f"inertia_{f}_{n}_{N}.npz"
    source = root / "rich.npz"
    if path.exists() and path.stat().st_mtime > max(
        p.stat().st_mtime
        for p in [source, Path("dynamic.py"), Path("interface.py"), Path("wing.py")]
    ):
        return path.name
    with np.load(source) as d:
        data = dict(d)
    c = json.loads(str(data["config"]))
    s = Stepper(data, 1 / (f * N), c["zeta"], n)
    x = data["x"]
    lever = (x[:, 0] + c["gap"]) * np.cos(c["incidence"])
    # Prescribed constant crank rate. Zero initial relative velocity and displacement.
    q = 2 * np.pi * (np.arange(6 * N) + 0.5) / N
    alpha = drive(c, q, 2 * np.pi * f)[2]
    result = []
    amplitudes = []
    for a in alpha:
        state = s.step(data["m"] * lever * a)
        result.append(state[:, 0])
        amplitudes.append(s.y[:, 0])
    z = np.array(result)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        time=(np.arange(len(z)) + 1) / (f * N),
        q=np.array(amplitudes),
        tip=z[:, np.argmax(x[:, 0])],
        peak=np.max(abs(z), axis=1),
    )
    tmp.replace(path)
    return path.name, np.max(abs(z[-N:])), np.max(abs(z[-N:, np.argmax(x[:, 0])]))


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        for v in pool.map(
            transient,
            [
                (Path(sys.argv[1]), f, n, N)
                for f in (4, 5, 6)
                for n, N in [(12, 240), (32, 240), (32, 480)]
            ],
        ):
            print(v)
