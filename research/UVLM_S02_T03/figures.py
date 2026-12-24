"""Offline figures from tabulated accepted results."""

import json, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from chain import root
from metrics import floors

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "figure.dpi": 145,
    }
)
blue, orange, green = "#21568c", "#c34822", "#178273"


def wave(tag, suffix):
    return pd.read_csv(root / (tag + suffix + "data") / "series.csv")


def panel(tag):
    a, c = wave(tag, "A"), wave(tag, "C")
    n = (len(a) - 1) // 2
    folder = root / (tag + "compare")
    q = np.arange(n + 1) * 360 / n
    fig, ax = plt.subplots(3, 2, figsize=(11, 8), sharex=True, layout="constrained")
    for plot, k, unit, scale in zip(
        ax.flat,
        ["tip", "twist", "thrust", "power", "Fz", "My"],
        ["mm", "deg", "N", "W", "N", "N m"],
        [1000, 180 / np.pi, 1, 1, 1, 1],
    ):
        for frame, b, col, ls in [
            (a, 2, blue, "-"),
            (c, 1, "#919799", ":"),
            (c, 2, orange, "-"),
            (c, (len(c) - 1) // n, green, "--"),
        ]:
            if col == green and b <= 2:
                continue
            y = frame[k].values[(b - 1) * n : b * n + 1] * scale
            plot.plot(
                q,
                y,
                color=col,
                lw=1.5,
                ls=ls,
                label=("A" if frame is a else "C") + str(b),
            )
        plot.set(title=f"{k}  /  {unit}", xticks=range(0, 361, 60), xlim=(0, 360))
        plot.grid(alpha=0.15)
    for p in ax[-1]:
        p.set_xlabel("Crank phase (deg)")
    ax[0, 0].legend(frameon=False, ncol=2)
    fig.suptitle(tag + "   |   Phase-aligned response", weight="bold")
    fig.savefig(folder / "cycles.png")
    plt.close(fig)

    x, y = [np.load(root / (tag + v + "data") / "strip2.npz") for v in "AC"]
    delta = y["T"] - x["T"]
    t = delta.sum(2)
    ns = t.shape[1]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    im = ax[0, 0].pcolormesh(
        np.arange(n) * 360 / n,
        np.arange(ns) + 1,
        np.roll(t, 1, axis=0).T,
        cmap="RdBu",
        shading="nearest",
        vmin=-abs(t).max(),
        vmax=abs(t).max(),
    )
    fig.colorbar(im, ax=ax[0, 0], label="N per strip")
    ax[0, 0].set(
        title="Signed thrust change, C2 minus A2",
        ylabel="Material column",
        xlabel="Crank phase (deg)",
    )
    val = t.mean(0)
    ax[0, 1].bar(np.arange(ns) + 1, val, color=np.where(val > 0, blue, orange))
    ax[0, 1].set(
        title="Cycle mean by column",
        ylabel="Thrust change (N)",
        xlabel="Material column",
    )
    for v, col in [("A", blue), ("C", orange)]:
        d = pd.read_csv(root / (tag + v + "data") / "local2.csv")
        z = d[d.station == sorted(d.station.unique())[2]].sort_values("phase")
        for k, ls in [("theta", "-"), ("alpha", "--")]:
            ax[1, 0].plot(z.phase, z[k], ls=ls, c=col, label=v + " " + k)
    ax[1, 0].set(
        title="Outer strip angle and wake-only incidence",
        ylabel="deg",
        xlabel="Crank phase (deg)",
    )
    ax[1, 0].legend(frameon=False, ncol=2)
    for v, col in [
        ("orientation", orange),
        ("rel", blue),
        ("wake", green),
        ("drive", "#777777"),
        ("delta", "black"),
    ]:
        d = pd.read_csv(folder / "normal2.csv")
        z = d[d.station == sorted(d.station.unique())[2]].sort_values("phase")
        ax[1, 1].plot(z.phase, z[v], label=v, color=col)
    ax[1, 1].legend(frameon=False, ncol=2)
    ax[1, 1].set(title="Normal inflow change", ylabel="m/s", xlabel="Crank phase (deg)")
    for p in [ax[0, 0], *ax[1]]:
        p.set(xticks=range(0, 361, 60), xlim=(0, 360))
        for r in [90, 270]:
            p.axvline(r, color="#888888", alpha=0.4, ls=":")
    fig.suptitle(tag + "   |   Both wings, beat 2", weight="bold")
    fig.savefig(folder / "distribution.png")
    plt.close(fig)
    if len(c) <= 2 * n + 1:
        return
    g = pd.read_csv(root / (tag + "Cdata") / "adjacent.csv")
    matrix = g.pivot(index="key", columns="beat", values="score")
    keys = [*floors, "localSpeed", "vzero", "wrinkled"]
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for i, col in enumerate(matrix.columns):
        ax.scatter(
            matrix.loc[keys, col].clip(lower=1e-5),
            keys,
            marker=["o", "s", "^", "D", "*"][i],
            label=f"{col-1} to {col}",
            s=24,
        )
    ax.axvspan(0.5, 2, color="#eeeeee")
    ax.axvline(1, c="black", lw=1)
    ax.set_xscale("log")
    ax.set(
        title=tag + "   |   Adjacent cycle checks",
        xlabel="Maximum ratio to threshold (pass at or below 1)",
    )
    ax.legend(frameon=False)
    fig.savefig(folder / "repeat.png")
    plt.close(fig)


def refinement(tag):
    fig, ax = plt.subplots(3, 2, figsize=(11, 8), layout="constrained", sharex=True)
    for row, k in enumerate(["thrust", "power", "twist"]):
        for j in [0, 1]:
            p = ax[row, j]
            for case, col in [("A", blue), ("C", orange)]:
                for suffix, ls in [("", "-"), ("fine", "--")]:
                    a = wave(tag + suffix, case)
                    n = (len(a) - 1) // 2
                    y = a[k].values[j * n + 1 : (j + 1) * n + 1]
                    p.plot(
                        np.arange(1, n + 1) * 360 / n,
                        y,
                        ls=ls,
                        color=col,
                        label=f"{case} {n}",
                    )
            p.set(
                title=f"Beat {j+1}",
                xticks=range(0, 361, 60),
                xlim=(0, 360),
                ylabel=["Thrust (N)", "Consumption (W)", "Twist (rad)"][row],
            )
            p.grid(alpha=0.15)
    ax[0, 0].legend(frameon=False, ncol=2)
    for p in ax[-1]:
        p.set_xlabel("Crank phase (deg)")
    fig.suptitle(tag + "   |   Native samples after the fork", weight="bold")
    fig.savefig(root / (tag + "compare") / "refinement.png")
    plt.close(fig)


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    for tag in sys.argv[2:]:
        panel(tag)
    if cfg["fine"] + "fine" in sys.argv[2:]:
        refinement(cfg["fine"])
