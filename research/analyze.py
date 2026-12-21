"""Independent 100-point scoring. Lift positive up. All pressure inputs from CSV."""
import csv
from pathlib import Path
import numpy as np

R = Path("research/results")
x = np.arange(100) / 100
a = np.array([0.0354, 0.000041, -0.0322, -0.00000089, 0.00046])
b = np.array([0, 0.3793, -0.00000195, -0.0035, -0.00000360])
k = np.arange(5)


def angle(t):
    u = np.outer(t, k)
    return np.cos(u) @ a + np.sin(u) @ b


u = np.outer(2 * np.pi * x, k)
up = np.cos(u) @ (k * b) - np.sin(u) @ (k * a) > 0
areas = {
    "blue": [0.072 * 0.024] * 3,
    "orange": [0.07 * 0.02112] * 3,
    "green": np.array([0.071, 0.06565, 0.04165]) * 0.015,
}


def save(name, rows):
    with (R / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(file):
    return np.loadtxt(file, delimiter=",", skiprows=1).T


def rms(y):
    return np.sqrt(np.mean(y * y))


def stats(y):
    out = dict(mean=y.mean(), rms=rms(y), minimum=y.min(), maximum=y.max(), std=y.std())
    for j, z in enumerate(np.fft.rfft(y)[1:4] * 2 / len(y), 1):
        out[f"A{j}"] = abs(z)
        out[f"phi{j}"] = np.angle(z, deg=True)
    return out


def errors(y, r):
    e = y - r
    out = dict(
        bias=e.mean(),
        mae=np.abs(e).mean(),
        rmse=rms(e),
        ac_rmse=e.std(),
        dc_pct=100 * e.mean() ** 2 / np.mean(e * e) if rms(e) > 0 else 0,
        rmsape=100 * abs(rms(y) / rms(r) - 1),
        corr=np.corrcoef(y, r)[0, 1],
    )
    for label, mask in [("up", up), ("down", ~up)]:
        for key, val in dict(
            bias=e[mask].mean(), mae=abs(e[mask]).mean(), rmse=rms(e[mask])
        ).items():
            out[label + "_" + key] = val
    ref_stats = stats(r)
    for key, v in stats(y).items():
        d = v - ref_stats[key]
        out["d_" + key] = (d + 180) % 360 - 180 if key.startswith("phi") else d
    return out


rows = []
normal = 0
for color, area in areas.items():
    for part, A in zip(["leading", "middle", "trailing"], area):
        label = color + "_" + part
        phase, p = np.loadtxt(
            "validation/experimental_data/"
            + label
            + "_point_experimental_pressures.csv",
            delimiter=",",
        ).T
        assert np.all(np.diff(phase) > 0)
        P = np.interp(x, phase, p) * 248.84
        N = 2 * A * P
        rows.append(
            dict(
                port=label,
                area_m2=A,
                mean_Pa=P.mean(),
                raw_N=N.mean(),
                official_N=(N * np.cos(angle(x))).mean(),
                cycle_N=(N * np.cos(angle(x * 2 * np.pi))).mean(),
            )
        )
        normal += N
refs = {
    "upstream": normal * np.cos(angle(x)),
    "cycle": normal * np.cos(angle(x * 2 * np.pi)),
}
waves = {
    p.stem: np.interp(x, read(p)[0], -read(p)[3])
    for p in sorted(R.glob("[FP]*x*t*b*csv"))
}
if (R / "official.csv").exists():
    t, y, l = read(R / "official.csv")
    np.testing.assert_allclose(y, refs["upstream"], atol=1e-14, rtol=0)
    seconds, z = read(R / "official_native.csv")
    np.testing.assert_allclose(
        l, np.interp((round(seconds[-1] * 3.3) - 1 + x) / 3.3, seconds, z), atol=1e-12
    )
    waves["official"] = l
if __name__ == "__main__":
    save("ports", rows)
    save(
        "metrics", [dict(case=key, **stats(y)) for key, y in {**refs, **waves}.items()]
    )
    save(
        "errors",
        [
            dict(case=key, reference=label, **errors(y, r))
            for key, y in waves.items()
            for label, r in refs.items()
        ],
    )
    np.savetxt(
        R / "aligned.csv",
        np.stack(
            [
                x,
                up,
                angle(x),
                angle(x * 2 * np.pi),
                normal,
                *refs.values(),
                *waves.values(),
            ],
            1,
        ),
        delimiter=",",
        header="phase,up,raw_rad,cycle_rad,normal_N,upstream,cycle," + ",".join(waves),
        comments="",
    )
    target = "F7x9t103b3ja0"
    if target in waves:
        save(
            "differences",
            [
                dict(case=key, vs=target, **errors(y, waves[target]))
                for key, y in waves.items()
                if key != target
            ],
        )
    print(
        "up",
        np.where(up)[0],
        "projection delta",
        errors(refs["cycle"], refs["upstream"]),
    )
    for key, y in {**refs, **waves}.items():
        e = errors(y, refs["upstream"])
        print(
            key,
            *[
                round(v, 6)
                for v in [y.mean(), rms(y), e["mae"], e["rmse"], e["corr"], e["dc_pct"]]
            ],
        )
