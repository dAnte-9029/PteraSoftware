"""Cycle summaries and measured sensitivity for phase-locked archives."""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from research.A3_1b.compare import stats, intervals


def rms(y):
    return np.mean(y * y) ** 0.5


def measure(y, dt):
    s = stats(y, dt)
    sign = np.array([r["work"] for r in intervals(y, dt)])
    s.update(
        positive=sign[sign > 0].sum(),
        negative=sign[sign < 0].sum(),
        absolute=abs(sign).sum(),
    )
    return s


def report(cfg, src, out):
    root = Path(cfg["archive"])
    c = json.loads((root / "config.json").read_text())
    n = c["period"]
    dt = 1 / (n * c["frequency"])
    out.mkdir()
    reference = pd.read_csv(root / "summary/beats.csv")
    ref = pd.read_csv(root / "summary/contrasts.csv")
    cases = {}
    beats = []
    sens = []
    turn = []
    base = [
        "total",
        "drive",
        "shape",
        "native",
        "alt",
        "Fz",
        "z0",
        "z1",
        "z2",
        "negative",
    ]

    def summarize(label, x):
        for b, i in enumerate(range(0, len(x) - 1, n), 1):
            for key, y in x.iloc[i : i + n + 1].items():
                u = y.to_numpy()
                s = measure(u, dt)
                if key == "total" and label in cases:
                    a = reference[
                        (reference["case"] == label)
                        & (reference.field == "power")
                        & (reference.beat == b)
                    ].iloc[0]
                    np.testing.assert_allclose(
                        [s["mean"], s["integral"]],
                        [a["mean"], a.integral],
                        atol=1e-10,
                        rtol=0,
                    )
                beats.append(dict(case=label, beat=b, field=key, **s))
                if key in base or key.endswith("A"):
                    for j in (n // 4, 3 * n // 4):
                        v = u[j - 5 : j + 6]
                        turn.append(
                            dict(
                                case=label,
                                beat=b,
                                field=key,
                                phase=j,
                                value=u[j],
                                low=v.min(),
                                high=v.max(),
                                mean=v.mean(),
                            )
                        )

    def compare(label, x, y, den=None):
        for key in x:
            a, b = [t[key].to_numpy()[:-1].reshape(2, n) for t in (x, y)]
            alt = {"total": "altTotal", "shape": "alt", "res": "altres"}.get(
                key, "alt" + key
            )
            v = (
                x[alt].to_numpy()[:-1].reshape(2, n) - a
                if alt in x
                else np.zeros_like(a)
            )
            for kind, metric in [("wave", rms), ("mean", lambda t: abs(t.mean()))]:
                history = max(map(metric, a - b))
                cycle = max(metric(t[0] - t[1]) for t in (a, b))
                speed = max(map(metric, v))
                native = (
                    max(map(metric, x.native.to_numpy()[:-1].reshape(2, n) - a))
                    if key == "total"
                    else 0
                )
                delta = history + cycle + max(speed, native)
                if key == "total" and den is not None:
                    delta = max(
                        delta,
                        ref[
                            (ref.pair == label)
                            & (ref.field == "power")
                            & (ref.metric == kind)
                        ].total.iloc[0],
                    )
                level = min(map(metric, a))
                stable = kind == "wave" or np.all(
                    np.sign([*a.mean(1), *b.mean(1)]) == np.sign(a.mean())
                )
                row = dict(
                    case=label,
                    field=key,
                    metric=kind,
                    history=history,
                    cycle=cycle,
                    speed=speed,
                    native=native,
                    change=delta,
                    level=level,
                    half=stable and level > 0.5 * delta,
                    base=stable and level > delta,
                    double=stable and level > 2 * delta,
                )
                if kind == "wave":
                    floor = (
                        0.01 * max(map(rms, a))
                        if den is None
                        else 0.01 * max(rms(t[key].to_numpy()[:-1]) for t in den)
                    )
                    for j, u in enumerate(a):
                        for h, val in enumerate(np.fft.rfft(u)[1:5] / n, 1):
                            amp = 2 * abs(val)
                            row[f"amp{j+3}_{h}"] = amp
                            for factor in [0.5, 1, 2]:
                                gate = max(floor, np.sqrt(2) * factor * delta)
                                row[f"phase{j+3}_{h}_{factor}"] = (
                                    np.angle(val, deg=True) if amp > gate else None
                                )
                sens.append(row)

    wings = list(c["packages"])
    for label in ["R0"] + [w + "-" + tag for w in wings for tag in "FS"]:
        x = pd.read_csv(src / (label + ".csv"))
        for key in ["drive", "shape", "total"]:
            print(label, key, "mirror", max(abs(x[key + "0wing"] - x[key + "1wing"])))
        if label != "R0":
            np.testing.assert_allclose(
                x["shape"],
                x.res + x.filter(regex="^P[0-9]+$").sum(axis=1),
                atol=1e-10,
                rtol=0,
            )
        x = x.copy()
        if label == "R0":
            x["negative"] = 0.0
        x["altTotal"] = x.drive + x.alt
        cases[label] = x.drop(columns=["step", "source", "q"])
        summarize(label, cases[label])

    def tail(label, tag):
        if label == "R0":
            return (
                cases[label]
                .iloc[: (4 if tag == "F" else 3) * n + 1]
                .reset_index(drop=True)
            )
        return cases[label + "-" + tag]

    def last(x):
        return x.iloc[-2 * n - 1 :].reset_index(drop=True)

    for w in wings + ["R0"]:
        compare(w, *[last(tail(w, t)) for t in "FS"])
    for left, right in [(w, "R0") for w in wings] + [tuple(wings)]:
        label = left + "_" + right
        dif = []
        for tag in "FS":
            l, r = tail(left, tag), tail(right, tag)
            cols = (
                base
                + ["altTotal"]
                + (
                    []
                    if right == "R0"
                    else [
                        "tip",
                        "twist",
                        "rear",
                        "slide",
                        "twistQA",
                        "slideQA",
                        "res",
                        "altres",
                    ]
                )
            )
            d = l[cols] - r[cols]
            summarize(label + "-" + tag, d)
            dif.append(last(d))
        compare(label, *dif, den=[last(l), last(r)])
    for name, rows in [("beats", beats), ("turn", turn), ("sensitivity", sens)]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    report(json.loads(Path(sys.argv[1]).read_text()), *map(Path, sys.argv[2:]))
