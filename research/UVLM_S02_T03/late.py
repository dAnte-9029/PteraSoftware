"""Changes after the prescribed record ends, using only accepted closed states."""

import json, sys
import pandas as pd
import numpy as np
from metrics import rms, adjacent
from chain import root


def late(cfg, name):
    d = root / (name + "Cdata")
    c = pd.read_csv(d / "series.csv")
    n = json.load(open(root.parent / cfg["archive"] / "config.json"))["period"]
    m = dict(np.load(root.parent / cfg["source"] / (name + cfg["suffix"]) / "mesh.npz"))
    indices = np.flatnonzero(abs(m["hz"]) < 0.01)
    subset = c[["v" + str(i + 1) for i in indices]].to_numpy()[1:]
    report = []
    previous = None
    for b in range(1, (len(c) - 1) // n + 1):
        z = np.load(d / f"strip{b}.npz")
        t = z["T"].sum(2)
        local = pd.read_csv(d / f"local{b}.csv")
        region = z["region"]
        v = subset[(b - 1) * n : b * n]
        stats = dict(beat=b, zeroNorm=np.sqrt(np.mean((v * v).sum(1))))
        if b > 1:
            stats.update(
                {
                    "zero" + k: u
                    for k, u in adjacent(previous, v, "subspace", 0.001).items()
                }
            )
        previous = v
        for col in range(t.shape[1]):
            stats[f"strip{col+1}"] = t[:, col].mean()
        for k in np.unique(region):
            stats[k] = t[region == k].sum() / n
        for field in [
            "alpha",
            "theta",
            "gamma",
            "dgamma",
            "wakez",
            "un",
            "thrust",
            "power",
        ]:
            for station, tab in local[local.region == "fastUp"].groupby("station"):
                stats[f"{field}_{station}"] = tab[field].mean()
        if b == 2:
            reference = t
        if b > 2:
            stats["vsSecondAbs"] = abs(t - reference).max()
            stats["vsSecondRms"] = rms(t - reference)
        report.append(stats)
    pd.DataFrame(report).to_csv(d / "late.csv", index=False)


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    for name in cfg["main"]:
        late(cfg, name)
