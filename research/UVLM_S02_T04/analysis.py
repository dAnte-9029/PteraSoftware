"""Compare matching beats and separate the change of axes from changed loads."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from incidence import frame, root
from metrics import rms

keys = ["T", "L", "thrust", "Fz", "My", "power", "rootPair", "lossPair"]


def read(tag, mode):
    d = root / (tag + mode + "data")
    return pd.read_csv(d / "series.csv").iloc[1:].reset_index(drop=True), dict(
        np.load(d / "loads.npz")
    )


def contributions(data, n):
    phase = data["phase"]
    rows = []
    for b, start in enumerate(range(0, len(phase), n), 1):
        s = slice(start, start + n)
        for part, labels in [("region", data["region"][s]), ("bin", phase[s] // 15)]:
            for label in np.unique(labels):
                mask = labels == label
                for k in ("T", "L"):
                    x = data[k][s][mask]
                    strips = x.sum(0) / n
                    for j, u in enumerate(strips):
                        rows.append(
                            dict(
                                beat=b,
                                partition=part,
                                group=label,
                                field=k,
                                column=j + 1,
                                samples=mask.sum(),
                                total=u.sum(),
                                unsteady=u[-1],
                                **{f"leg{i}": v for i, v in enumerate(u[:-1])},
                            )
                        )
    result = pd.DataFrame(rows)
    for k in ("T", "L"):
        for _, t in result[result.field == k].groupby("partition"):
            np.testing.assert_allclose(
                t.groupby("beat").total.sum(),
                data[k].reshape(-1, n, *data[k].shape[1:]).sum((1, 2, 3)) / n,
                atol=1e-10,
            )
    return result


def compare(a, b, kind):
    for k in keys:
        x, y = a[k].to_numpy(), b[k].to_numpy()
        yield dict(
            kind=kind,
            key=k,
            base=x.mean(),
            value=y.mean(),
            delta=(y - x).mean(),
            wave=rms(y - x),
            maxAbs=abs(y - x).max(),
        )


def screen(d, beat, mid):
    x = pd.read_csv(d / f"stations{beat}.csv")
    screens = [("mid", x[x.chord == mid]), ("grid", x[x.step % 10 == 0])]
    for name, tab in screens:
        for (phase, band), u in tab.groupby(
            [
                "region",
                np.where(
                    tab.column <= tab.column.max() / 2,
                    "inner",
                    np.where(tab.column == tab.column.max(), "tip", "outer"),
                ),
            ]
        ):
            row = dict(
                beat=beat,
                screen=name,
                region=phase,
                band=band,
                count=len(u),
                maxAlpha=abs(u.alpha).max(),
                minSpeed=np.hypot(u.un, u.uc).min(),
                minChord=u.uc.min(),
                load=u.weight.sum(),
                normalError=abs(u.normalError).max(),
            )
            for key, mask in dict(
                large=abs(u.alpha) >= 30,
                severe=abs(u.alpha) >= 45,
                low=u.low,
                reverse=u.reverse,
                weak=u.weak,
            ).items():
                row[key] = mask.sum()
                row[key + "Load"] = u.weight[mask].sum()
            yield row


def case(tag, name, angle, n, nc):
    a, x = read(tag, "A")
    c, y = read(tag, "C")
    z, _ = read(name, "C")
    m = len(c) // n
    assert len(a) == 2 * n and m >= 3
    s = slice(n, 2 * n)
    rows = list(compare(a[s], c[s], "feedback"))
    rows += list(compare(c[-2 * n : -n], c[-n:], "drift"))
    rows += list(compare(z[s], c[s], "incidence"))
    for i in range(2, m):
        rows += list(compare(c[s], c[i * n : (i + 1) * n], f"late{i+1}"))
    d = root / (tag + "compare")
    d.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "paired.csv", index=False)
    delta = {k: y[k][: len(a)] - x[k] for k in ("T", "L")}
    delta.update(phase=x["phase"], region=x["region"])
    np.testing.assert_array_equal(x["region"], y["region"][: len(a)])
    pd.concat(
        [
            contributions(data, n).assign(mode=mode)
            for data, mode in [(x, "A"), (y, "C"), (delta, "C-A")]
        ]
    ).to_csv(d / "contributions.csv", index=False)
    risks = []
    for mode, count in [("A", 2), ("C", m)]:
        folder = root / (tag + mode + "data")
        for b in range(1, count + 1):
            risks.extend(dict(row, mode=mode) for row in screen(folder, b, nc // 2))
    pd.DataFrame(risks).to_csv(d / "risk.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for (ax, bx, cx), k in zip(axes, ["L", "T"]):
        for label, v, t, color in [("A", x, a, "#b34622"), ("C", y, c, "#127a78")]:
            ax.plot(np.arange(1, n + 1) * 360 / n, t[k][s], label=label, color=color)
            bx.plot(
                np.arange(1, v[k].shape[1] + 1),
                v[k][s].sum(2).mean(0),
                ".-",
                label=label,
                color=color,
            )
        for p in [ax, bx]:
            p.axhline(0, color="grey", lw=0.6)
            p.legend()
        ax.set(xlabel="Crank (deg)", ylabel=k + " (N)", xlim=(0, 360))
        bx.set(xlabel="Material column", ylabel="Mean " + k + " (N)")
        r = delta[k][s].sum(2).T
        peak = abs(r).max() or 1
        im = cx.imshow(
            r,
            aspect="auto",
            extent=[0, 360, 0.5, len(r) + 0.5],
            origin="lower",
            vmin=-peak,
            vmax=peak,
            cmap="RdBu_r",
        )
        cx.set(
            xlabel="Crank (deg)", ylabel="Material column", title=k + " C minus A (N)"
        )
        fig.colorbar(im, ax=cx)
    fig.suptitle(f"{name}   {angle:+g} deg   |   beat 2   |   both wings")
    fig.savefig(d / "phase.png", dpi=140)
    plt.close(fig)
    result = []
    for mode, table in [("A", a), ("C", c)]:
        zero = read(name, mode)[0]
        for beat, g in table.groupby(table.index // n):
            mean = g[keys].mean()
            row = dict(mode=mode, beat=beat + 1, **mean)
            if beat < len(zero) // n:
                orig = zero.iloc[beat * n : (beat + 1) * n][keys].mean()
                row.update({"delta_" + k: mean[k] - orig[k] for k in keys})
                for k in ["L", "T"]:
                    fixed = mean["Fz" if k == "L" else "thrust"]
                    row["axes_" + k] = mean[k] - fixed
                    row["load_" + k] = fixed - orig[k]
            result.append(row)
    return pd.DataFrame(result).assign(tag=tag, model=name, angle=angle)


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    c = json.load(open(Path(cfg["archive"]) / "config.json"))
    cases = {k: (k, 0) for k in cfg["main"]}
    cases.update({k: v[:2] for k, v in cfg["cases"].items()})
    df = pd.concat(
        [
            case(tag, name, angle, c["period"], c["nc"])
            for tag, (name, angle) in cases.items()
        ]
    )
    df.to_csv(root / "means.csv", index=False)
    df[df["mode"] == "C"].groupby("tag").tail(2).groupby("tag")[keys].mean().to_csv(
        root / "last.csv"
    )
    slopes = []
    for (name, mode, beat), g in df.groupby(["model", "mode", "beat"]):
        t = g.set_index("angle")[keys]
        for a in t.index:
            if a > 0 and -a in t.index and 0 in t.index:
                for k in keys:
                    v = t[k]
                    slopes.append(
                        dict(
                            model=name,
                            mode=mode,
                            beat=beat,
                            key=k,
                            angle=a,
                            slope=(v[a] - v[-a]) / (2 * a),
                            even=(v[a] + v[-a]) / 2 - v[0],
                        )
                    )
    pd.DataFrame(slopes).to_csv(root / "slopes.csv", index=False)
