"""Phase-locked diagnostics. Input directories are immutable."""

import csv, json, sys
from pathlib import Path
import numpy as np

root = Path(__file__).parent / "private"
primary = "thrust Fz My power".split()
names = "Fx Fy Fz Mx My Mz thrust power bdfPower".split()


def save(folder, name, rows):
    with (folder / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def stats(y, dt):
    x = y[:-1]
    n = len(x)
    h = np.fft.rfft(x) / n
    row = dict(
        mean=x.mean(),
        high=x.max(),
        low=x.min(),
        imax=x.argmax(),
        imin=x.argmin(),
        rms=rms(x),
        end=y[-1],
    )
    for j in range(1, 5):
        row["real" + str(j)] = h[j].real
        row["imag" + str(j)] = h[j].imag
    h[:5] = 0
    row["rest"] = rms(np.fft.irfft(n * h, n))
    bins = (y[:-1] + y[1:]) * dt / 2
    row["integral"] = bins.sum()
    row["down"] = bins[n // 4 : 3 * n // 4].sum()
    row["up"] = bins.sum() - row["down"]
    return row


def intervals(y, dt):
    pieces = []
    for j, (a, b) in enumerate(zip(y, y[1:])):
        nodes = [(j, a), (j + 1, b)]
        if a * b < 0:
            nodes.insert(1, (j + a / (a - b), 0))
        for (l, u), (r, v) in zip(nodes, nodes[1:]):
            sign = np.sign(u + v)
            if not pieces or pieces[-1]["sign"] != sign:
                pieces.append(dict(sign=sign, start=l, end=l, work=0.0))
            pieces[-1]["end"] = r
            pieces[-1]["work"] += (r - l) * (u + v) * dt / 2
    return pieces


def cases(cfg):
    for j, m in enumerate(cfg["beats"]):
        yield "R" + str(j), Path(cfg["rigid"]) / str(j), m, None
    for w in cfg["packages"]:
        for tag, start in zip("FS", cfg["start"], strict=True):
            yield w + "-" + tag, root / (w + "-" + tag), (cfg["end"] - start) // cfg[
                "period"
            ], start


def pairs(cfg):
    a, b = cfg["packages"]
    return [(a, "R0"), (b, "R0"), (a, b)]


def read(d, m, n, start):
    with (d / "steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == m * n + 1
    x = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "stamp"}
    assert np.isfinite(list(x.values())).all()
    assert np.array_equal(x["step"], np.arange(len(rows)))
    assert np.array_equal(x["phase"], x["step"] % n)
    if start is not None:
        assert np.array_equal(x["source"], x["step"] + start)
    return x


def main(cfg, out):
    n = cfg["period"]
    ref = cfg["reference"]
    dt = ref["dt"]
    speed = np.linalg.norm(cfg["flow"])
    force = cfg["rho"] * speed**2 * ref["area"] / 2
    scales = dict(
        zip(
            names,
            [force] * 3
            + [force * ref["chord"]] * 3
            + [force, force * speed, force * speed],
        )
    )
    waves = {}
    errors = []
    for label, d, m, start in cases(cfg):
        x = read(d, m, n, start)
        for key, v in x.items():
            i = abs(v).argmax()
            errors.append(
                dict(
                    case=label,
                    field=key,
                    step=i,
                    source=i + (start or 0),
                    value=v[i],
                    minimum=v.min(),
                    count=np.count_nonzero(v),
                )
            )
        waves[label] = {
            k: np.stack([x[k][j * n : j * n + n + 1] for j in range(m)]) for k in names
        }
    save(out, "errors", errors)
    for a, b in pairs(cfg):
        for tag in ("-F", "-S"):
            left = waves[a + tag]
            right = waves[b if b == "R0" else b + tag]
            waves[a + "_" + b + tag] = {
                k: v - right[k][: len(v)] for k, v in left.items()
            }
    bands = []
    beats = []
    adj = []
    windows = []
    for label, series in waves.items():
        for key, cycles in series.items():
            ratios = []
            for j, y in enumerate(cycles):
                ids = dict(case=label, field=key, beat=j + 1)
                row = stats(y, dt)
                beats.append({**ids, **row})
                if key in ("power", "bdfPower"):
                    parts = intervals(y, dt)
                    assert abs(sum(t["work"] for t in parts) - row["integral"]) < 1e-9
                    bands.extend({**ids, **p} for p in parts)
                if not j:
                    continue
                x = y[:-1]
                prev = cycles[j - 1, :-1]
                D = max(rms(x), rms(prev), 0.01 * scales[key])
                delta = x - prev
                hi = x.max() - prev.max()
                lo = x.min() - prev.min()
                ratio = max(rms(delta) / 0.01, abs(hi) / 0.03, abs(lo) / 0.03) / D
                ratios.append(ratio)
                for table, value in [(adj, ratio), (windows, max(ratios[-2:]))]:
                    if table is windows and j < 2:
                        continue
                    item = dict(
                        **ids,
                        ratio=value,
                        strict=value <= 0.5,
                        standard=value <= 1,
                        loose=value <= 2,
                    )
                    if table is adj:
                        item.update(
                            D=D,
                            rms=rms(delta),
                            mean=delta.mean(),
                            high=hi,
                            low=lo,
                            worst=abs(delta).argmax(),
                        )
                    table.append(item)
    for name, table in zip(
        ("beats", "intervals", "adjacent", "windows"), (beats, bands, adj, windows)
    ):
        save(out, name, table)
    np.savez_compressed(
        out / "waves.npz",
        **{l + "_" + k: v for l, s in waves.items() for k, v in s.items()},
    )
    ranks = []
    harmonics = []
    contrasts = []
    controls = []
    for a, b in pairs(cfg):
        label = a + "_" + b
        for key in primary:

            def tail(name, k=key):
                return waves[name][k][-2:, :-1]

            main = tail(label + "-F")
            short = tail(label + "-S")
            alt = dict(short=short)
            if b == "R0":
                for i in (4, 5):
                    alt["late" + str(i + 1)] = tail(a + "-F") - waves[b][key][i, :-1]
                alt["seed"] = tail(a + "-F") - tail("R1")
                alt["shortSeed"] = tail(a + "-S") - waves["R1"][key][1:3, :-1]
            if key == "power":
                alt["bdf"] = tail(label + "-F", "bdfPower")
                alt["shortBdf"] = tail(label + "-S", "bdfPower")
            # Keep scalar ranking distinct from direction of the difference waveform.
            lhs = tail(a + "-F")
            candidates = dict(main=(lhs, lhs - main))
            for tag, delta in alt.items():
                left = tail(
                    a + ("-S" if tag.startswith("short") else "-F"),
                    "bdfPower" if tag.lower().endswith("bdf") else key,
                )
                candidates[tag] = (left, left - delta)
            for tag, (left, right) in candidates.items():
                for j, (l, r) in enumerate(zip(left, right)):
                    ranks.append(
                        dict(
                            pair=label,
                            field=key,
                            beat=j + 3,
                            variant=tag,
                            mean=l.mean() - r.mean(),
                            rms=rms(l) - rms(r),
                            high=l.max() - r.max(),
                            low=l.min() - r.min(),
                            wave=rms(l - r),
                        )
                    )
            changes = {k: main - v for k, v in alt.items()}
            changes["beat"] = np.diff(main, axis=0)
            changes["shortBeat"] = np.diff(short, axis=0)
            if b == "R0":
                changes["shortSeed"] = short - alt["shortSeed"]
            if key == "power":
                changes["shortBdf"] = short - alt["shortBdf"]
            for tag, v in changes.items():
                for i, x in enumerate(v):
                    controls.append(
                        dict(
                            pair=label,
                            field=key,
                            control=tag,
                            beat=i + 5 - len(v),
                            mean=x.mean(),
                            rms=rms(x),
                            maxAbs=abs(x).max(),
                            worst=abs(x).argmax(),
                        )
                    )
            for metric, func in [("mean", np.mean), ("wave", rms)]:

                def magnitude(x):
                    return max(abs(func(y)) for y in x)

                def group(*keys):
                    return max(
                        [magnitude(changes[k]) for k in keys if k in changes] + [0.0]
                    )

                items = dict(
                    history=group("short"),
                    cycle=group("beat", "shortBeat"),
                    late=group("late5", "late6"),
                    seed=group("seed", "shortSeed"),
                    velocity=group("bdf", "shortBdf"),
                )
                total = sum(items.values())
                values = [func(v) for v in main]
                stable = all(
                    (func(v) * values[0] > 0 if metric == "mean" else v @ main[0] > 0)
                    for arr in [main, *alt.values()]
                    for v in arr
                )
                signal = min(map(abs, values))
                cosine = min(
                    (
                        (v @ main[0]) / (n * rms(v) * rms(main[0]))
                        if rms(v) * rms(main[0])
                        else 0
                    )
                    for arr in [main, *alt.values()]
                    for v in arr
                )

                contrasts.append(
                    dict(
                        pair=label,
                        field=key,
                        metric=metric,
                        b3=values[0],
                        b4=values[1],
                        s2=func(short[0]),
                        s3=func(short[1]),
                        **items,
                        total=total,
                        cosine=cosine,
                        stable=stable,
                        half=stable and signal > 0.5 * total,
                        base=stable and signal > total,
                        double=stable and signal > 2 * total,
                    )
                )
            # Use the full measured wave perturbation as a conservative harmonic gate.
            for j, signal in enumerate(main):
                D = max(rms(lhs[j]), rms(lhs[j] - signal), 0.01 * scales[key])
                for order, h in enumerate((np.fft.rfft(signal) / n)[1:5], 1):
                    amp = 2 * abs(h)
                    gate = max(0.01 * D, np.sqrt(2) * contrasts[-1]["total"])
                    harmonics.append(
                        dict(
                            pair=label,
                            field=key,
                            beat=j + 3,
                            order=order,
                            amplitude=amp,
                            gate=gate,
                            phaseRad=np.angle(h) if amp > gate else "",
                        )
                    )
    save(out, "ranks", ranks)
    save(out, "harmonics", harmonics)
    save(out, "controls", controls)
    save(out, "contrasts", contrasts)


if __name__ == "__main__":
    out = root / sys.argv[1]
    out.mkdir()
    main(json.loads((root / "config.json").read_text()), out)
