"""Time-aligned comparisons. No phase fitting or subtraction of causal shares."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from metrics import harmonic, rms, wrap
from fluid import check, peak


def compare(a, b, dt, n, floor):
    """Time is axis zero. Vector reports use all components for RMS."""
    diff = b - a
    j = np.argmax(abs(diff))
    i = np.unravel_index(j, diff.shape)[0]
    answer = dict(rms=rms(diff), peak=peak(diff), at=int(i + 1), baseline=rms(a))
    if a.ndim == 1:
        answer.update(mean=diff.mean(), impulse=dt * diff.sum(), signed=diff[i])
        if len(a) == n:
            u, v = harmonic(a), harmonic(b)
            if abs(u) > 0.1 * max(floor, rms(a)) and abs(v) > 0.1 * max(floor, rms(b)):
                answer["phase"] = wrap(np.angle(v, deg=True) - np.angle(u, deg=True))
    else:
        answer["meanNorm"] = rms(diff.mean(axis=0))
        answer["impulseNorm"] = dt * len(a) * answer["meanNorm"]
    return answer


def windows(n, count, future):
    for i in range(count):
        yield f"past{i+1}", slice(i * n, (i + 1) * n)
    for d in (4, 2):
        yield f"1/{d}", slice(count * n, count * n + n // d)
    for i in range(count, count + future):
        yield f"post{i-count+1}", slice(i * n, (i + 1) * n)


def read(root, kind, n, beats):
    folder = root / (kind + "data")
    x = pd.read_csv(folder / "motion.csv")
    flow = pd.concat([pd.read_csv(folder / f"flow{j+1}.csv") for j in range(beats)])
    assert np.array_equal(x.step.values[1:], flow.step.values)
    x = x.join(flow.set_index("step"), on="step")
    assert len(x) == n * beats + 1
    v = dict(np.load(folder / "fields.npz"))
    v.update({k: x[k].values for k in x})
    v["dgField"] = (
        np.diff(v["gammaField"], axis=0, prepend=v["gammaField"][:1])
        / x.elapsed.iloc[1]
    )
    return x, v


def evaluate(job, scale, ref, beats, root=Path("private")):
    n, count = job["period"], job["duration"]
    x, a = read(root, "hold", n, count + beats)
    dt = x.elapsed.iloc[1]
    rows = []
    k0 = count * n
    join = []
    for kind in ("change", "replay"):
        y, b = read(root, kind, n, count + beats)
        for k in (
            "step",
            "elapsed",
            "q",
            "beta",
            "rate",
            "hz",
            "hzRate",
            "driveAcc",
            "boundaryRate",
            "boundaryAcc",
        ):
            err = peak(a[k][k0:] - b[k][k0:])
            check(err, 1e-9)
            join.append(
                dict(
                    kind=kind,
                    key=k,
                    match=err,
                    margin=peak(a[k][k0 - 4 : k0 + 1] - b[k][k0 - 4 : k0 + 1]),
                )
            )
        for k in ("surface", "velocity", "edge", "gammaField"):
            v = b[k][k0] - a[k][k0]
            if kind == "replay" and k != "gammaField":
                check(a[k][k0:] - b[k][k0:], 1e-9)
            join.append(
                dict(
                    kind=kind,
                    key=k,
                    match=peak(v),
                    margin=peak(a[k][k0 - 2 : k0 + 1] - b[k][k0 - 2 : k0 + 1]),
                )
            )
        diff = {}
        for key, settings in scale.items():
            if key not in b:
                continue
            absolute, floor = settings
            v, w = a[key][1:], b[key][1:]
            if v.ndim == 1:
                diff[key] = w - v
            last = v[-n:]
            drift = rms(last - v[-2 * n : -n])
            err = max(drift, ref.get(key, 0.0))
            threshold = max(absolute, 0.01 * rms(last))
            for tag, s in windows(n, count, beats):
                d = compare(v[s], w[s], dt, n, floor)
                score = max(d["rms"], d["peak"] / 3) / threshold
                rows.append(
                    dict(
                        kind=kind,
                        key=key,
                        window=tag,
                        drift=drift,
                        reference=ref.get(key, np.nan),
                        noise=err,
                        gate=threshold,
                        score=score,
                        half=score > 0.5,
                        nominal=score > 1,
                        double=score > 2,
                        resolved=d["rms"] > err,
                        **d,
                    )
                )
        pd.DataFrame(
            dict(
                step=x.step.values[1:],
                elapsed=x.elapsed.values[1:],
                phase=x.phase.values[1:],
                **diff,
            )
        ).to_csv(root / (kind + "-diff.csv"), index=False)
    pd.DataFrame(rows).to_csv(root / "comparison.csv", index=False)
    pd.DataFrame(join).to_csv(root / "match.csv", index=False)


if __name__ == "__main__":
    path, scale, ref, beats = sys.argv[1:]
    evaluate(*(json.loads(Path(p).read_text()) for p in (path, scale, ref)), int(beats))
