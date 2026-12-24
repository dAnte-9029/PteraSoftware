"""Accounting identities for accepted histories. No dynamics are altered."""

import numpy as np
import pandas as pd
from fluid import check, effective
from metrics import harmonic, wrap
from local import strip, product
from chain import root


def strength(h, b):
    c, o = h.c, h.o
    n = c.period
    sl = slice((b - 1) * n + 2, b * n + 2)
    old = slice((b - 1) * n + 1, b * n + 1)
    gamma = o["gamma"][sl]
    prev = o["gamma"][old]
    e = np.array([effective(a, p, c).T for a, p in zip(gamma, prev)])
    strengths = np.concatenate([e, ((gamma - prev) / c.dt)[:, :, None]], axis=2)
    return -o["F"][sl, :, :, 0], strengths


def separate(pair):
    (f, a), (g, b) = pair
    valid = (abs(a) > 1e-10) & (abs(b) > 1e-10)
    x = np.divide(f, a, out=np.zeros_like(f), where=valid)
    y = np.divide(g, b, out=np.zeros_like(g), where=valid)
    term = (b - a) * (x + y) / 2
    other = (y - x) * (a + b) / 2
    weak = np.where(valid, 0, g - f)
    check(g - f - term - other - weak, 1e-9)
    return np.stack([term, other, weak], axis=-1)


def split_wave(a, b):
    # Complex midpoint identity, used only for observable harmonics.
    n = len(a)
    u, v = harmonic(a), harmonic(b)
    t = np.exp(2j * np.pi * np.arange(n) / n)
    if min(abs(u), abs(v)) < 1e-9:
        return np.full((n, 3), np.nan)
    i, j = u / abs(u), v / abs(v)
    size = ((abs(v) - abs(u)) * (i + j) / 2 * t).real
    timing = ((j - i) * (abs(u) + abs(v)) / 2 * t).real
    check(size + timing - ((v - u) * t).real)
    return np.stack([size, timing, b - a - size - timing], axis=1)


def local_change(a, b):
    for key in ("step", "station", "phase"):
        check(a[key].values - b[key].values)

    def vector(t, k):
        return t[[k + x for x in "xyz"]].values

    n, m = vector(a, "N"), vector(b, "N")
    d = b[["station", "phase", "region", "step"]].copy()
    d["orientation"] = product(m - n, (vector(a, "U") + vector(b, "U")) / 2)
    for key, sign in [("drive", -1), ("rel", -1), ("wake", 1)]:
        d[key] = sign * product((n + m) / 2, vector(b, key) - vector(a, key))
    d["delta"] = b.un - a.un
    check(
        d[["orientation", "drive", "rel", "wake"]].sum(axis=1).values - d.delta.values,
        1e-9,
    )
    d["alpha"] = wrap(b.alpha - a.alpha)
    for k in ["gamma", "dgamma", "theta", "thrust", "power", "relz", "un"]:
        d[k] = b[k] - a[k]
        for station, group in a.groupby("station"):
            loc = group.index
            x = split_wave(a.loc[loc, k].values, b.loc[loc, k].values)
            d.loc[loc, [k + "Size", k + "Timing", k + "Rest"]] = x
    return d


def table(folder, ref, case, b, components):
    def data(name):
        path = root / (name + "data")
        return dict(np.load(path / f"strip{b}.npz")), pd.read_csv(
            path / f"local{b}.csv"
        )

    (x, a), (y, c) = data(ref), data(case)
    assert np.array_equal(x["region"], y["region"])
    diff = local_change(a, c)
    diff.to_csv(folder / f"normal{b}.csv", index=False)
    blocks = []
    for name, tab in [("A", a), ("C", c), ("delta", diff)]:
        for k in ["all", "fastUp", "fastDown", "top", "bottom", "up", "down"]:
            z = tab if k == "all" else tab[tab.region == k]
            group = z.groupby("station")
            u = group.mean(numeric_only=True)
            for label in ["un", "gamma", "dgamma", "alpha", "theta", "thrust", "power"]:
                u[label + "Rms"] = group[label].apply(lambda a: np.sqrt((a * a).mean()))
            blocks.append(u.assign(region=k, case=name))
    pd.concat(blocks).to_csv(folder / f"stations{b}.csv")
    t = y["T"] - x["T"]
    p = y["power"] - x["power"]
    n, ns = t.shape[:2]
    check(t - components.sum(-1), 1e-9)
    region = x["region"]
    phase = x["phase"]
    masks = {"all": np.ones(n, bool), **{r: region == r for r in np.unique(region)}}
    for start in range(0, 360, 15):
        masks[f"deg{start}"] = (phase >= start) & (phase < start + 15)
    rows = []
    for k, m in masks.items():
        for j in [*range(ns), -1]:
            col = slice(None) if j < 0 else slice(j, j + 1)
            d = t[m, col]
            z = components[m, col]
            terms = d.sum((0, 1)) / n
            value = d.sum() / n
            net = d.sum(2)
            row = dict(
                beat=b,
                region=k,
                column=j + 1,
                count=m.sum(),
                thrust=value,
                A=x["T"][m, col].sum() / n,
                C=y["T"][m, col].sum() / n,
                power=p[m, col].sum() / n,
                loss=net.clip(max=0).sum() / n,
                gain=net.clip(min=0).sum() / n,
            )
            for i, name in enumerate(["right", "front", "left", "back", "unsteady"]):
                row[name] = terms[i]
                for r, q in enumerate(["Strength", "Factor", "Weak"]):
                    row[name + q] = z[:, :, i, r].sum() / n
            rows.append(row)
    pd.DataFrame(rows).to_csv(folder / f"contributions{b}.csv", index=False)
    return t.sum(2), p, phase


def compare(a, c, tag):
    dest = root / (tag + "compare")
    dest.mkdir(exist_ok=True)
    for b in (1, 2):
        parts = separate([strength(h, b) for h in [a, c]])
        table(dest, tag + "A", tag + "C", b, strip(parts, a.c))
