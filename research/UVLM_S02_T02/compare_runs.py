"""Paired intervals, screening, iteration sensitivity and offline diagnostic figures."""

import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from diagnostics import rms, peak


def auxiliary(cfg, name, out, feed, tight, branches):
    base = cfg["branch"]
    n = (cfg["end"] - base) // 2
    frames = []
    for branch in branches:
        for path in sorted(branch.glob("[0-9]*.npz")):
            with np.load(path) as z:
                frames.append(
                    dict(
                        step=int(z["step"]),
                        **{k: float(z[k]) for k in z.files if k.startswith("B_")},
                    )
                )
    pd.DataFrame(frames).to_csv(out / "bridge.csv", index=False)
    changes = []
    previous_energy_difference = 0.0
    for path in sorted(tight.glob("[0-9]*.npz")):
        with np.load(path) as z, np.load(feed / path.name) as t:
            row = dict(
                step=int(z["step"]),
                residual=float(z["residual"]),
                nominal=float(t["residual"]),
            )
            for key in [
                "x",
                "r",
                "vel",
                "points",
                "F",
                "gamma",
                "release",
                "power",
                "rootPower",
                "My",
                "Fz",
                "thrust",
                "lin",
                "ang",
                "energy",
                "U",
                "material",
                "loss",
                "root",
            ]:
                row["delta_" + key] = peak(z[key] - t[key])
            row["budgetDelta"] = abs(
                (z["rootPower"] + z["material"] - t["rootPower"] - t["material"])
                * cfg["dt"]
                - (z["loss"] - t["loss"])
                - (z["U"] + z["energy"] - t["U"] - t["energy"])
                + previous_energy_difference
            )
            previous_energy_difference = z["U"] + z["energy"] - t["U"] - t["energy"]
            changes.append(row)
    pd.DataFrame(changes).to_csv(out / "tolerance.csv", index=False)
    a, c = [pd.read_csv(out / (k + ".csv")) for k in "AC"]
    labels = [
        "tip",
        "twist",
        "rear",
        "slide",
        "front",
        "thrust",
        "Fz",
        "My",
        "power",
        "drive",
        "shape",
        "rootPower",
        "nativePower",
        "res",
        "vzero",
        "Qzero",
        "Pzero",
    ]
    labels.extend(
        [
            f"{k}{i}{t}"
            for i in range(1, 11)
            for k, t in [("Q", "A"), ("Q", "B"), ("P", ""), ("v", "")]
        ]
    )
    rows = []
    phases = []
    for key in labels:
        u, v = [x[key].to_numpy()[:-1].reshape(2, n) for x in [a, c]]
        for j in [0, 1]:
            for skip in ([0, 1, n // 12, n // 4] if j == 0 else [0]):
                left, right = u[j, skip:], v[j, skip:]
                rows.append(
                    dict(
                        field=key,
                        beat=j + 1,
                        skip=skip,
                        meanA=left.mean(),
                        meanC=right.mean(),
                        meanDelta=(right - left).mean(),
                        rmsA=rms(left),
                        rmsC=rms(right),
                        rmsDelta=rms(right - left),
                        cycleA=rms(u[0, skip:] - u[1, skip:]),
                        cycleC=rms(v[0, skip:] - v[1, skip:]),
                    )
                )
            for h in range(1, 5):
                fa, fc = [2 * np.fft.rfft(x[j])[h] / n for x in (u, v)]
                level = max(rms(u[j]), rms(v[j]))
                limit = max(1e-8, 0.01 * level)
                good = min(abs(fa), abs(fc)) >= limit
                phases.append(
                    dict(
                        field=key,
                        beat=j + 1,
                        h=h,
                        ampA=abs(fa),
                        ampC=abs(fc),
                        delta=abs(fc) - abs(fa),
                        phaseA=np.angle(fa, deg=True) if abs(fa) >= limit else np.nan,
                        phaseC=np.angle(fc, deg=True) if abs(fc) >= limit else np.nan,
                        shift=np.angle(fc / fa, deg=True) if good else np.nan,
                        threshold=limit,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "intervals.csv", index=False)
    pd.DataFrame(phases).to_csv(out / "phase.csv", index=False)
    plot(out, name, a, c, n, cfg["main"][name])


def plot(out, name, a, c, n, main):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.grid": True,
            "grid.alpha": 0.15,
        }
    )
    for group, channels in [
        (
            "waves",
            [
                ("tip", "Tip in moving frame / mm", 1000),
                ("twist", "Chord angle / deg", 180 / np.pi),
                ("thrust", "Thrust / N", 1),
                ("Fz", "Vertical force / N", 1),
                ("My", "Pitch moment / N m", 1),
                ("front", "Active hinge / N m", 1),
                ("power", "Air to wings / W", 1),
                ("shape", "Deformation / W", 1),
            ],
        ),
        (
            "modes",
            [
                (f"Q{main}A", "Primary Q, current layer", 1),
                (f"v{main}", "Primary modal velocity", 1),
                (f"Q{main+1}A", "Secondary Q, current layer", 1),
                (f"v{main+1}", "Secondary modal velocity", 1),
                ("rear", "Rear joint relative angle / deg", 180 / np.pi),
                ("slide", "Rear joint slide / mm", 1000),
                ("vzero", "Near-zero subspace speed", 1),
                ("rootPower", "Root input / W", 1),
            ],
        ),
    ]:
        fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=True)
        x = np.arange(2 * n + 1) * 360 / n
        for ax, (key, label, k) in zip(axes.flat, channels):
            for data, color, tag in [(a, "#34495e", "A"), (c, "#cc4627", "C")]:
                ax.plot(x, k * data[key], color=color, lw=1.55, label=tag)
            ax.axvspan(0, 30, color="#f9cb68", alpha=0.24)
            ax.axvline(360, color="#34495e", lw=0.7)
            ax.set_title(label, loc="left")
            ax.set_xticks(np.arange(0, 721, 90))
        axes[0, 0].legend(ncol=2, loc="upper right")
        fig.supxlabel("Crank angle from branch / deg")
        fig.suptitle(
            name + "   |   A  one-way       C  feedback       •   no phase shift"
        )
        fig.tight_layout()
        fig.savefig(out / (group + ".png"), dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    config, name, out, feed, tight, *bridges = sys.argv[1:]
    cfg = json.load(open(config))
    cfg.update(
        dt=json.load(open(Path(cfg["archive"]) / "config.json"))["reference"]["dt"]
    )
    auxiliary(cfg, name, Path(out), Path(feed), Path(tight), list(map(Path, bridges)))
