import csv
from concurrent.futures import ProcessPoolExecutor
import sys, json
from pathlib import Path
import numpy as np
import model  # noqa: F401 - make A1 numerical helpers available
from interface import weights


def harm(x):
    return np.abs(2 * np.fft.rfft(x) / len(x))[1:6]


def norm(x):
    return np.linalg.norm(x, axis=-1)


def process(d, beats=10):
    suffix = "" if beats == 10 else str(beats)
    if not (d / f"{beats:02}.npz").exists():
        return
    with np.load(d / "mesh.npz") as z:
        m = dict(z)
    X = m["X"]
    t = m["tr"]
    e = m["e"]
    M = m["M"]
    a, b = m["roots"]
    tip = X[:, 0].argmax()
    cfg = json.loads(str(m["c"]))
    skin = bool(m["skin"])
    dt = float(m["dt"])
    n = int(m["N"])
    ss = np.array([0.25, 0.5, 0.75, 0.9]) * X[:, 0].max()
    edge = np.array(cfg["edge"])
    chord = np.interp(ss, *edge.T)
    pts = np.stack([np.repeat(ss, 9), np.outer(chord, np.linspace(0, 1, 9)).ravel()], 1)
    W = weights(X[:, :2], t, pts)
    series = {}
    mom = []
    maxerr = 0.0
    cost = []
    peak = []
    for cyc in range(1, beats + 1):
        with np.load(d / f"{cyc:02}.npz") as z:
            x = z["Xt"]
            V = z["V"]
            r = z["root"]
            R = z["rotation"]
            beta = z["beta"]
            B = R[:, a]
            local = x @ B
            dx = local - X
            F = M[:, 0, None] * z["acc"][:, :, :3]
            T = M[:, 3, None] * z["acc"][:, :, 3:]
            total = r[:, :, :3].sum(1)
            torque = (r[:, :, 3:] + np.cross(x[:, [a, b]], r[:, :, :3])).sum(1)
            mom.append(
                [
                    norm(F.sum(1) - total).max(),
                    norm((T + np.cross(x, F)).sum(1) - torque).max(),
                ]
            )
            P = (M[:, 0, None] * V[:, :, :3]).sum(1)
            L = (
                M[:, 3, None] * V[:, :, 3:] + np.cross(x, M[:, 0, None] * V[:, :, :3])
            ).sum(1)
            maxerr = max(maxerr, z["err"].max())
            cost.extend(z["cost"])
            s = dict(
                time=(np.arange(n) + 1 + (cyc - 1) * n) * dt,
                q=z["q"],
                beta=beta,
                angle=z["phi"],
                relative=z["phi"] - beta,
                slide=z["slide"],
                drive=r[:, 0, 4] + m["fixed"] * r[:, 1, 4],
                power=(r[:, 0, 4] + m["fixed"] * r[:, 1, 4]) * z["rate"],
                kin=z["energy"],
                potential=z["U"] - m["base"],
                diss=z["loss"],
                beamstrain=abs(z["beam"][:, :, 2]).max(1),
                axial=abs(z["beam"][:, :, 3]).max(1),
                moment=norm(z["end"][:, :, [3, 4, 5]]).max(1),
                tip=norm(dx[:, tip]),
                dt_cpu=z["cost"],
            )
            from wing import drive

            ratio = (
                drive(cfg, z["q"])[1]
                if not d.name.endswith("_sin")
                else drive(cfg, np.pi / 2)[0] * np.cos(z["q"])
            )
            s["crank"] = s["drive"] * ratio
            for j, k in enumerate("xyz"):
                s["tip_" + k] = x[:, tip, j]
                s["def_" + k] = dx[:, tip, j]
                s["P" + k] = P[:, j]
                s["L" + k] = L[:, j]
                s["F" + k] = total[:, j]
                s["M" + k] = torque[:, j]
                for ii, prefix in enumerate(("front", "rear")):
                    s[prefix + "F" + k] = r[:, ii, j]
                    s[prefix + "M" + k] = r[:, ii, 3 + j]
            if skin:
                surf = (
                    (W @ local.transpose(1, 0, 2).reshape(len(X), -1))
                    .reshape(4, 9, n, 3)
                    .transpose(2, 0, 1, 3)
                )
                line = surf[:, :, 8] - surf[:, :, 0]
                tw = np.arctan2(line[:, :, 2], line[:, :, 1])
                cam = surf - surf[:, :, :1]
                height = cam[:, :, :, 2] * np.cos(tw[:, :, None]) - cam[
                    :, :, :, 1
                ] * np.sin(tw[:, :, None])
                for k in range(4):
                    s[f"twist{k}"] = tw[:, k]
                    s[f"LE{k}"] = surf[:, k, 0, 2]
                    s[f"TE{k}"] = surf[:, k, -1, 2]
                    s[f"chord{k}"] = norm(line[:, k])
                    s[f"camber{k}"] = abs(height[:, k]).max(1) / chord[k]
                sig = z["film"]
                s["tension"] = sig[:, :, 2].max(1)
                s["slack"] = (sig[:, :, 3] <= 0) @ m["area"] / m["area"].sum()
                s["loose"] = (sig[:, :, 4] <= 0) @ m["area"] / m["area"].sum()
                s["jac"] = np.sqrt(
                    np.maximum(
                        0,
                        np.prod(1 + 2 * (sig[:, :, 3:5] - cfg["T"] / cfg["C"]), axis=2),
                    )
                ).min(1)
            for k, v in s.items():
                series.setdefault(k, []).append(v)
            peak.append(s["tip"].max())
    y = {k: np.concatenate(v) for k, v in series.items()}

    def integral(v):
        return np.cumsum((v + np.r_[0, v[:-1]]) * dt / 2)

    y["Win"] = integral(y["power"])
    y["D"] = np.cumsum(y["diss"])
    y["defect"] = y["Win"] - y["D"] - y["kin"] - y["potential"]

    def imp(p, f):
        v = np.column_stack([y[p + i] for i in "xyz"])
        b = np.column_stack([integral(y[f + i]) for i in "xyz"])
        return norm(v - b).max() / norm(v).max()

    np.savetxt(
        d / f"history{suffix}.csv",
        np.array(list(y.values())).T,
        header=",".join(y),
        delimiter=",",
        comments="",
        fmt="%.10g",
    )
    z = {k: v[-n:] for k, v in y.items()}
    peakabs = lambda name: float(abs(z[name]).max())
    a = y["def_z"]
    sub = y["tip"]
    modes = m["modes"]
    influence = np.zeros_like(M)
    influence[:, 2] = X[:, 0]
    influence[:, 4] = -1
    participation = ((influence * M)[m["free"]] @ modes) ** 2 / (influence**2 * M).sum()
    j = participation.argmax()
    metrics = dict(
        name=d.name,
        nodes=len(X),
        elements=len(e),
        pre=float(m["err"]),
        freq=m["hz"][j],
        part=participation[j],
        peak_mm=1000 * peakabs("tip"),
        peak_all_mm=1000 * sub.max(),
        cycle_mm=1000 * np.sqrt(np.mean((a[-n:] - a[-2 * n : -n]) ** 2)),
        slide_mm=1000 * peakabs("slide"),
        angle_deg=np.rad2deg(peakabs("relative")),
        tau=peakabs("drive"),
        power=peakabs("power"),
        avgW=z["power"].mean(),
        strain=peakabs("beamstrain"),
        axial=peakabs("axial"),
        bend=peakabs("moment"),
        Win=y["Win"][-1],
        loss=y["D"][-1],
        defect=y["defect"][-1],
        err_pct=100 * abs(y["defect"]).max() / (dt * abs(y["power"]).sum()),
        force=max(np.array(mom)[:, 0]),
        torque=max(np.array(mom)[:, 1]),
        P_pct=100 * imp("P", "F"),
        L_pct=100 * imp("L", "M"),
        newton=maxerr,
        ms=np.mean(cost) * 1000,
    )
    for k in ("slack", "tension", "twist2", "camber2", "jac"):
        metrics[k] = (
            np.min(z[k]) if k == "jac" and skin else peakabs(k) if skin else np.nan
        )
    for i, v in enumerate(harm(z["def_z"])):
        metrics["H" + str(i + 1)] = v * 1000
    (d / f"details{suffix}.json").write_text(
        json.dumps(
            dict(
                peaks=peak,
                hz=m["hz"].tolist(),
                participation=participation.tolist(),
                momentum=mom,
            )
        )
    )
    return metrics


if __name__ == "__main__":
    root = Path(sys.argv[1])
    from functools import partial

    beats = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    with ProcessPoolExecutor(6) as pool:
        rows = [
            r
            for r in pool.map(
                partial(process, beats=beats),
                sorted(p.parent for p in root.glob("*/mesh.npz")),
            )
            if r
        ]
    if rows:
        with (root / ("results.csv" if beats == 10 else f"results{beats}.csv")).open(
            "w"
        ) as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
