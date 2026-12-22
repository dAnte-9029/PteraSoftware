import sys, json
import numpy as np
from model import Wing
import time, os
from concurrent.futures import ProcessPoolExecutor


def bench(i):
    c = json.load(open(sys.argv[1]))
    w = Wing(c, 0.065, True)
    w.equilibrate()
    dt = 1 / 1200
    for j in range(48):
        w.step(dt, 0.006 * (1 - np.cos((j + 1) * 0.047)) * (1 + 0.0002 * i))
    return w.x.max()


if __name__ == "__main__":
    for k in (1, 4, 8, 12):
        t = time.perf_counter()
        with ProcessPoolExecutor(k) as pool:
            list(pool.map(bench, range(12 * k, 12 * k + 12)))
        print(os.environ["OMP_NUM_THREADS"], k, time.perf_counter() - t, flush=True)
