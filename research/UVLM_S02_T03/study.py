"""Process accepted chains. Run once per completed horizon."""

import json, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from chain import root
from history import read, summary
from local import analyze
from attribution import compare
from audit import geometry, monitor, audit
from metrics import align, stats, wrap, rms, floors


def case(args):
    cfg, name, fine, beats = args
    tag = name + ("fine" if fine else "")
    histories = []
    for mode, n in [("A", 2), ("C", beats)]:
        h = read(cfg, name, fine, mode, n)
        histories.append(h)
        summary(h, n, mode)
        geometry(h)
        if mode == "C" or fine:
            start = h.c.first if mode == "A" else h.c.branch + 1
            monitor(
                h.folder,
                map(h.checkpoint, range(start, h.c.branch + n * h.c.period + 1)),
            )
            audit(h)
        analyze(h, mode, n)
    compare(*histories, tag)
    return tag


def differences(cfg, tag, refine):
    out = root / (tag + "compare")
    tags = [tag, tag + "fine"] if refine else [tag]
    series = {
        t: {
            case: pd.read_csv(root / (t + case + "data") / "series.csv")
            for case in "AC"
        }
        for t in tags
    }
    c = json.load(open(root.parent / cfg["archive"] / "config.json"))
    n = c["period"]
    rigid = pd.read_csv(root.parent / cfg["rigid"] / "steps.csv")
    columns = [
        *floors,
        "nativePower",
        "drive",
        "shape",
        "rate",
        "vzero",
        "slack",
        "wrinkled",
        *[f"thrust{i}" for i in range(5)],
    ]
    rows = []
    sensitivity = []
    for beat in [1, 2]:
        for k in columns:
            if k == "surface":
                continue
            waves = {}
            for j, t in enumerate(tags):
                m = n * (j + 1)
                sub = slice((beat - 1) * m, beat * m + 1)
                a, b = align(*(series[t][case][k].values[sub] for case in "AC"), k)
                waves[t] = {"A": a, "C": b, "delta": b - a}
                if not j and k in rigid:
                    start = cfg["branch"] - c["start"][0] + sub.start
                    waves[t]["R0"] = rigid[k].values[start : start + n + 1] * (
                        -1 if k == "power" else 1
                    )
                records = {}
                for case, x in waves[t].items():
                    r = stats(x, c["reference"]["dt"] / (j + 1))
                    records[case] = r
                    r.update(beat=beat, key=k, n=m, case=case)
                    rows.append(r)
                for h in range(1, 5):
                    for field in ["amp", "phase"]:
                        col = field + str(h)
                        d = records["C"][col] - records["A"][col]
                        records["delta"]["shift" + col] = (
                            wrap(d) if field == "phase" else d
                        )
            if not refine:
                continue
            for case in ["A", "C", "delta"]:
                lo, hi = [waves[t][case] for t in tags]
                l, r = align(lo, hi[::2], k)
                x, y = [
                    stats(z, c["reference"]["dt"] / f) for z, f in ((lo, 1), (hi, 2))
                ]
                q = {
                    key: wrap(y[key] - v) if key.startswith("phase") else y[key] - v
                    for key, v in x.items()
                }
                if case == "delta":
                    for h in range(1, 5):
                        for field in ["amp", "phase"]:
                            col = field + str(h)
                            d = []
                            for j, t in enumerate(tags):
                                pair = [
                                    stats(waves[t][z], c["reference"]["dt"] / (1 + j))[
                                        col
                                    ]
                                    for z in "AC"
                                ]
                                d.append(pair[1] - pair[0])
                            q["shift" + col] = (
                                wrap(d[1] - d[0]) if field == "phase" else d[1] - d[0]
                            )
                sensitivity.append(
                    dict(
                        beat=beat,
                        key=k,
                        case=case,
                        evenRms=rms(r[1:] - l[1:]),
                        evenMax=abs(r[1:] - l[1:]).max(),
                        evenMean=np.mean(r[1:] - l[1:]),
                        **q,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False)
    if refine:
        pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)


if __name__ == "__main__":
    conf, action, *args = sys.argv[1:]
    cfg = json.load(open(conf))
    if action == "cases":
        jobs = [
            (cfg, w, bool(int(f)), int(n)) for w, f, n in (s.split(",") for s in args)
        ]
        with ProcessPoolExecutor(min(2, len(jobs))) as pool:
            print(list(pool.map(case, jobs)))
    elif action == "compare":
        for name in args:
            differences(cfg, name, name == cfg["fine"])
