"""All graphics generated from A0 exports. Display units use mN and degrees."""
from analyze import R, refs, waves, x, np, stats, csv, rms
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a6b5c4",
        "axes.labelcolor": "#23354d",
        "text.color": "#172b47",
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e1e9ef",
        "lines.linewidth": 2,
    }
)
P, F, O, C = "#005c9f", "#dd5a2c", "#27324a", "#0b957b"


def output(fig, name):
    fig.savefig(R / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def data(name):
    return list(csv.DictReader((R / (name + ".csv")).open()))


def axes(title, n=2):
    fig, ax = plt.subplots(1, n, figsize=(11, 3.8), layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    return fig, ax


sim = waves["official"]
exp = refs["upstream"]
free = waves["F6x6t89b2ja0"]
fig, (a, b) = axes("Lift over the last cycle  /  case C")
for y, label, col, style in [
    (exp, "Published projection", O, "-"),
    (refs["cycle"], "Cycle projection", C, "--"),
    (sim, "Official solve", P, "-"),
    (free, "Free, same grid", F, ":"),
]:
    a.plot(x * 100, y * 1000, style, label=label, color=col)
for ax in (a, b):
    for i in [0, 75]:
        ax.axvspan(i, i + 25, color="#eaf3ff", zorder=-3)
    ax.axhline(0, color="#8698ae", lw=0.8)
    ax.set(
        xlim=(0, 100),
        xlabel="Cycle (%)   /   blue shading = upstroke",
        xticks=range(0, 101, 25),
    )
e = (sim - exp) * 1000
b.plot(x * 100, e, label="Simulation minus experiment", color=F)
b.axhline(e.mean(), ls="--", label="Mean bias", color=O)
b.plot(x * 100, e - e.mean(), color=C, label="Centered error")
a.set_ylabel("Lift (mN)")
b.set_ylabel("Error (mN)")
for ax in (a, b):
    ax.legend(fontsize=8, framealpha=0.94, loc="upper right")
output(fig, "lift")
fig, (a, b) = axes("Harmonic errors  /  relative to published projection")
for i, (y, name, col) in enumerate(
    [
        (sim, "Official", P),
        (free, "Free, same grid", F),
        (refs["cycle"], "Reprojection only", C),
    ]
):
    d = {k: v - stats(exp)[k] for k, v in stats(y).items()}
    a.bar(
        np.arange(4) + 0.25 * (i - 1),
        [d[k] * 1000 for k in ("mean", "A1", "A2", "A3")],
        0.25,
        color=col,
        label=name,
    )
    b.bar(
        np.arange(3) + 0.25 * (i - 1),
        [(d["phi" + str(j)] + 180) % 360 - 180 for j in (1, 2, 3)],
        0.25,
        color=col,
    )
a.set(
    xticks=range(4),
    xticklabels=["Mean", "H1", "H2", "H3"],
    ylabel="Mean or amplitude difference (mN)",
)
b.set(
    xticks=range(3),
    xticklabels=["H1", "H2", "H3 (weak)"],
    ylabel="Wrapped phase difference (deg)",
)
a.legend(fontsize=8)
output(fig, "harmonics")
fig, axs = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
for i, (variable, grid) in enumerate(
    [
        ("Panels per wing (2x4 to 6x12)", [(c, 2 * c, 40, 2) for c in (2, 3, 4, 6)]),
        ("Intervals per cycle", [(3, 6, n, 2) for n in (20, 40, 80, 120)]),
        ("Simulated cycles", [(3, 6, 40, b) for b in (1, 2, 3, 4)]),
    ]
):
    for w, col, label in [("P", P, "Prescribed"), ("F", F, "Free")]:
        xx = [[c * s, n, b][i] for c, s, n, b in grid]
        ys = [waves[f"{w}{c}x{s}t{n}b{b}ja0"] for c, s, n, b in grid]
        axs[0, i].plot(xx, [1000 * rms(y) for y in ys], "o-", color=col, label=label)
        axs[1, i].plot(xx, [1e3 * rms(y - ys[-1]) for y in ys], "o-", color=col)
        for ax in axs[:, i]:
            ax.set_xticks(xx)
    axs[1, i].set_xlabel(variable)
axs[0, 0].legend(fontsize=8)
axs[0, 0].set_ylabel("Lift RMS (mN)")
axs[1, 0].set_ylabel("RMSE to last point (mN)")
fig.suptitle(
    "Independent refinements  /  baseline 3x6 per wing, 40 intervals, two cycles",
    fontweight="bold",
)
output(fig, "convergence")
fig, (a, b) = axes("Native CPU cost  /  two cycles")
for w, col, label in [("P", P, "Prescribed"), ("F", F, "Free")]:
    rec = data("timing" + w)
    for ax, kk in [(a, "intervals"), (b, "panels")]:
        pairs = sorted(
            (int(r[kk]), float(r["solve_s"]))
            for r in rec
            if r["beats"] == "2"
            and r["method"] == "joukowski"
            and r["alpha"] == "0"
            and (
                (ax == a and r["panels"] == "36")
                or (
                    ax == b
                    and r["intervals"] == "40"
                    and int(r["span"]) == 2 * int(r["chord"])
                )
            )
        )
        ax.plot(*zip(*pairs), "o-", color=col, label=label)
        ax.set_yscale("log")
        ax.set_xticks([x[0] for x in pairs])
a.set(xlabel="Intervals per cycle (36 panels)", ylabel="Solve time (s, log scale)")
b.set(
    xlabel="Both wings, total panels (40 intervals)", ylabel="Solve time (s, log scale)"
)
a.legend()
output(fig, "cost")
fig, (a, b) = axes("What the nine ports measure  /  prescribed wake, Pressure method")
for sample, col in [("grid", P), ("nine", F)]:
    rr = [r for r in data("operator") if r["source"] == sample and r["s"] == "18"]
    a.plot(
        [int(r["c"]) for r in rr],
        [1e3 * float(r["rms"]) for r in rr],
        "o-",
        color=col,
        label=sample,
    )
a.axhline(
    1e3 * rms(refs["cycle"]), ls="--", color=O, label="Experiment, cycle projection"
)
a.set(xlabel="Chordwise panels (18 spanwise)", ylabel="RMS (mN)", xticks=[6, 9, 12, 15])
a.legend(fontsize=8)
rr = data("local_pressure")[-9:]
for i, (key, col) in enumerate([("exp_Pa", O), ("sim_Pa", C)]):
    b.bar(
        np.arange(9) + 0.34 * (i - 0.5),
        [float(r[key]) for r in rr],
        0.34,
        color=col,
        label=["Experiment", "Sim. 15x18"][i],
    )
b.set(
    xticks=range(9),
    xticklabels=["BL", "BM", "BT", "OL", "OM", "OT", "GL", "GM", "GT"],
    ylabel="Mean pressure (Pa)",
    xlabel="Blue / Orange / Green, leading to trailing",
)
b.legend(fontsize=8)
output(fig, "ports")
