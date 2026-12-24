"""Phase-aligned diagnostics. Inputs include a shared initial sample."""

import numpy as np
import pandas as pd


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def wrap(x):
    return (x + 180) % 360 - 180


def harmonic(x, h=1):
    return 2 * np.fft.rfft(x, axis=0)[h] / len(x)


floors = dict(
    surface=0.001,
    tip=0.001,
    twist=0.01,
    rear=0.01,
    slide=0.0001,
    front=0.01,
    thrust=0.1,
    Fz=0.1,
    My=0.01,
    power=1.0,
    rootPower=1.0,
    received=1.0,
    energy=0.01,
    U=0.01,
    bend=1e-5,
    torsion=1e-5,
)
means = {"power", "thrust", "rootPower"}
angles = {"twist", "rear"}


def align(x, y, key):
    if key in angles:
        x, y = np.unwrap(x), np.unwrap(y)
        y = y + 2 * np.pi * np.round(np.mean(x - y) / (2 * np.pi))
    return x, y


def adjacent(x, y, key, floor):
    x, y = align(x, y, key)
    den = max(rms(x), rms(y), floor)
    valley, peak = [
        np.max(abs(f(x, axis=0) - f(y, axis=0))) / den for f in [np.min, np.max]
    ]
    phase = np.nan
    if x.ndim == 1:
        a, b = harmonic(x), harmonic(y)
        if abs(a) > 0.1 * max(floor, rms(x)) and abs(b) > 0.1 * max(floor, rms(y)):
            phase = wrap(np.angle(b, deg=True) - np.angle(a, deg=True))
    delta = y.mean() - x.mean()
    mean = abs(delta) / max(abs(y.mean()), abs(x.mean()), floor)
    wave = rms(x - y) / den
    score = max(
        wave / 0.01,
        peak / 0.03,
        valley / 0.03,
        abs(phase) / 2 if np.isfinite(phase) else 0,
        mean / 0.01 if key in means else 0,
    )
    return dict(
        wave=wave,
        peak=peak,
        valley=valley,
        phase=phase,
        mean=mean,
        delta=delta,
        absolute=rms(x - y),
        score=score,
        scale=den,
    )


def window(scores, threshold):
    good = np.asarray(scores) <= threshold
    hits = np.flatnonzero(good[1:] & good[:-1])
    return int(hits[0] + 3) if hits.size else None


def repeat(D, n, folder):
    tests = dict(
        floors,
        local=0.001,
        vzero=0.001,
        slack=0.001,
        wrinkled=0.001,
        modalSpeed=0.001,
        localSpeed=0.001,
        localWork=0.01,
        zeroWork=0.01,
    )
    rows = []
    for k, f in tests.items():
        if k not in D:
            continue
        values = D[k][1:]
        assert len(values) % n == 0
        for b in range(1, len(values) // n):
            rows.append(
                dict(
                    key=k,
                    beat=b + 1,
                    **adjacent(
                        values[(b - 1) * n : b * n], values[b * n : (b + 1) * n], k, f
                    ),
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(folder / "adjacent.csv", index=False)
    windows = []
    for k, g in result.groupby("key"):
        for factor in [0.5, 1.0, 2.0]:
            windows.append(
                dict(
                    key=k,
                    factor=factor,
                    end=window(g.score, factor),
                    final=(g.score.tail(2) <= factor).all() and len(g) >= 2,
                )
            )
    pd.DataFrame(windows).to_csv(folder / "windows.csv", index=False)
    return result


def stats(x, dt):
    # Right-sided integral and harmonics referred to the physical zero phase.
    y = x[1:]
    d = dict(
        mean=y.mean(),
        left=x[:-1].mean(),
        trap=np.trapezoid(x, dx=dt),
        rms=rms(y),
        low=y.min(),
        high=y.max(),
        start=x[0],
        lowAt=(y.argmin() + 1) * 360 / len(y),
        highAt=(y.argmax() + 1) * 360 / len(y),
        after30=y[len(y) // 12 :].mean(),
    )
    for h in range(1, 5):
        v = harmonic(np.roll(y, 1), h)
        d["amp" + str(h)] = abs(v)
        d["phase" + str(h)] = (
            np.angle(v, deg=True) if abs(v) > max(0.01 * rms(y), 1e-10) else np.nan
        )
    return d


def budgets(x, dt, folder, b):
    y = x.iloc[1:]
    fields = dict(
        root=y.rootPower * dt,
        air=y.received * dt,
        point=y.power * dt / 2,
        native=y.nativePower * dt / 2,
        loss=y.loss,
        dK=np.diff(x.energy),
        dU=np.diff(x.U),
    )
    d = pd.DataFrame(fields, index=y.index)
    d["res"] = d.root + d.air - d.loss - d.dK - d.dU
    d["cumulative"] = d.res.cumsum()
    d["step"] = y.step
    row = dict(
        beat=b,
        **{k: d[k].sum() for k in fields},
        signed=d.res.sum(),
        absSum=d.res.abs().sum(),
        worst=d.res.abs().max(),
        at=d.step[d.res.abs().idxmax()],
        fraction=d.res.sum() / (abs(d.root) + abs(d.air)).sum(),
        lin=y.lin.max(),
        ang=y.ang.max(),
    )
    for key, force in [("p", "f"), ("h", "m")]:
        p = x[[key + str(i) for i in range(3)]].values
        f = x[[force + str(i) for i in range(3)]].values
        e = np.diff(p, axis=0) - dt * f[1:]
        d[key] = np.linalg.norm(e, axis=1)
        for i, v in enumerate(e.sum(0)):
            row[key + str(i)] = v
        row[key + "Abs"] = d[key].sum()
        row[key + "Worst"] = d[key].max()
        row[key + "Trap"] = np.linalg.norm(
            p[-1] - p[0] - np.trapezoid(f, dx=dt, axis=0)
        )
    d.to_csv(folder / f"budget{b}.csv", index=False)
    return row
