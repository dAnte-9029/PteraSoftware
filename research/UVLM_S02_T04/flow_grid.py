"""Fill the unsampled chord rows of new cases using saved histories only."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from response import read, query


def fill(cfg, label):
    mode, beats = label[-2], int(label[-1])
    h = read(cfg, label[:-2], mode, beats)
    c = h.c
    n = c.ns * c.nc
    saved = h.fluid(c.first, c.branch + beats * c.period, ["edge", "release"])
    rb = np.zeros((2 * n, 4))
    rb.reshape(2, c.nc, c.ns, 4)[:, -1, :, 3] = 0.03 * c.chord
    ids = np.arange(n)
    ids = ids[ids // c.ns != c.nc // 2 - 1]
    groups = np.load(h.folder / "loads.npz")["region"]
    for b in range(1, beats + 1):
        path = h.folder / f"coverage{b}.csv"
        rows = []
        for i in range((b - 1) * c.period + 1, b * c.period + 1):
            if i % 10 == 0:
                continue
            r = query(h, i, saved["edge"], saved["release"], ids, rb)
            force = h.o["F"][i + 1, ids].sum(1)
            rows.append(
                pd.DataFrame(
                    dict(
                        step=r["step"],
                        phase=r["phase"],
                        region=groups[i - 1],
                        column=ids % c.ns + 1,
                        chord=ids // c.ns + 1,
                        alpha=r["alpha"],
                        un=r["un"],
                        uc=r["uc"],
                        normalError=r["normalError"],
                        weight=np.linalg.norm(force, axis=1),
                    )
                )
            )
        extra = pd.concat(rows)
        sample = pd.read_csv(h.folder / f"stations{b}.csv")
        tab = pd.concat([extra, sample[extra.columns]], ignore_index=True)
        assert (
            len(tab) == c.period * n
            and not tab.duplicated(["step", "column", "chord"]).any()
        )
        tab.to_csv(path, index=False)
        print(path, flush=True)


if __name__ == "__main__":
    conf, workers, *labels = sys.argv[1:]
    cfg = json.load(open(conf))
    with ProcessPoolExecutor(int(workers)) as pool:
        jobs = [pool.submit(fill, cfg, t) for t in labels]
        for job in jobs:
            job.result()
