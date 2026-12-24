"""Read the original branch and successive accepted layers, never wrap a cycle."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from diagnostics import series
from coupling import Port
from fluid import S, check
from model import log
from chain import root
from metrics import budgets, repeat, stats


def stack(files, keys):
    rows = []
    for path in files:
        with np.load(path) as z:
            rows.append({k: z[k] for k in keys})
    return {k: np.stack([r[k] for r in rows]) for k in keys}


def read(cfg, name, fine, mode, beats):
    factor = 2 if fine else 1
    branch = cfg["branch"] * factor
    a = Path(cfg["archive"])
    c = S(**json.load(open(a / "config.json")))
    c.period *= factor
    c.dt = c.reference["dt"] / factor
    c.chord = c.reference["chord"]
    c.flow = np.array(c.flow)
    c.branch = branch
    c.first = c.start[0] * factor
    n = c.period
    count = beats * n
    tag = name + ("fine" if fine else "")
    src = Path(cfg["source"])
    folder = src / (name + cfg["fineSuffix" if fine else "suffix"])
    m = dict(np.load(folder / "mesh.npz"))
    with np.load(src / (name + ".npz")) as z:
        port = Port(c, z)
    path = a / (name + "-F")

    def checkpoint(i):
        case = "A" if i <= branch else mode
        if not fine and i <= cfg["end"]:
            return Path(cfg["feed"]) / (name + "feed") / f"{i}.npz"
        return root / (tag + case) / f"{i}.npz"

    def fluid(first, last, keys):
        stop = last if mode == "A" else min(last, branch)
        base = {}
        if not fine and first <= stop:
            for k in keys:
                file = "forces" if k == "F" else k
                base[k] = np.load(path / (file + ".npy"), mmap_mode="r")[
                    first - c.first : stop + 1 - c.first
                ]
            first = stop + 1
        if first <= last:
            saved = stack(map(checkpoint, range(first, last + 1)), keys)
            for k in keys:
                base[k] = np.concatenate([base[k], saved[k]]) if k in base else saved[k]
        return base

    keys = "x r vel angle root energy U loss acc beta rate q slide film".split()

    def structure(seg):
        names = dict(x="Xt", vel="V", r="rotation", angle="phi")
        with np.load(folder / f"{seg:02}.npz") as z:
            return {k: z[names.get(k, k)] for k in keys}

    seg = branch // n
    prev = structure(seg)
    orig = {k: v[-2:] for k, v in prev.items()}
    first = branch - c.first
    if mode == "A":
        assert beats == 2
        parts = [orig, structure(seg + 1), structure(seg + 2)]
        o = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        o.update(fluid(branch - 1, branch + count, ["F", "gamma"]))
        z = None
        if fine:
            native = fluid(branch, branch + count, ["nativePower"])["nativePower"]
        else:
            native = pd.read_csv(path / "steps.csv").bdfPower.values[first:]
    else:
        z = stack(
            map(checkpoint, range(branch + 1, branch + count + 1)),
            keys
            + " F gamma load points couplePower historyPower power nativePower residual".split(),
        )
        orig.update(fluid(branch - 1, branch, ["F", "gamma"]))
        o = {k: np.concatenate([v, z[k]]) for k, v in orig.items()}
        start = (
            fluid(branch, branch, ["nativePower"])["nativePower"][0]
            if fine
            else pd.read_csv(path / "steps.csv").bdfPower.iloc[first]
        )
        native = np.r_[start, z["nativePower"]]
    D = series(c, m, port, o, z, cfg["main"][name])
    D["nativePower"] = native
    D["step"] = np.arange(branch, branch + count + 1)
    check(D["q"] - (D["step"] * c.dt * c.frequency - 1) * 2 * np.pi)
    if z is not None:
        check(D["power"][1:] - z["power"], 1e-8)
    if not fine:
        saved = pd.read_csv(Path(cfg["feed"]) / (name + "summary") / (mode + ".csv"))
        for k in [
            "thrust",
            "Fz",
            "My",
            "tip",
            "twist",
            "power",
            "rootPower",
            "slide",
            "received",
        ]:
            check(D[k][: len(saved)] - saved[k].values, 1e-8)
    R = Rotation.from_euler("y", o["beta"][1:, None]).as_matrix()
    local = o["x"][1:] @ R - m["x"]
    D["surface"] = port.H @ local
    D["tip"] -= float(port.H[c.ns] @ m["x"][:, 2])
    rot = R.transpose(0, 2, 1)[:, None] @ o["r"][1:] @ m["r"].transpose(0, 2, 1)
    u = np.concatenate([local, log(rot.reshape(-1, 3, 3)).reshape(local.shape)], 2)
    free = m["free"]
    coord = u[:, free] @ (m["M"][free, None] * m["modes"])
    main = cfg["main"][name]
    D["bend"], D["torsion"] = coord[:, main - 1], coord[:, main]
    D["modalSpeed"] = D[f"v{main}"]
    D["zeroWork"] = D["Pzero"]
    if main > 1:
        D["local"] = D[f"local{main-1}"]
        D["localSpeed"] = D[f"v{main-1}"]
        D["localWork"] = D[f"P{main-1}"]
    D["slack"] = (o["film"][1:, :, 2] <= 0) @ m["area"] / m["area"].sum()
    D["wrinkled"] = (o["film"][1:, :, 1] <= 0) @ m["area"] / m["area"].sum()
    D["rate"] = o["rate"][1:]
    D["power"] = -D["power"]
    D["nativePower"] = -D["nativePower"]
    return S(
        c=c,
        m=m,
        port=port,
        o=o,
        D=D,
        z=z,
        fluid=fluid,
        checkpoint=checkpoint,
        folder=root / (tag + mode + "data"),
    )


def summary(h, beats, mode):
    D, c, folder = h.D, h.c, h.folder
    folder.mkdir(exist_ok=True)
    x = pd.DataFrame({k: v for k, v in D.items() if k != "surface"})
    x.to_csv(folder / "series.csv", index=False)
    if mode == "C":
        repeat(D, c.period, folder)
    rows = []
    sums = []
    for b in range(1, beats + 1):
        sub = x.iloc[(b - 1) * c.period : b * c.period + 1]
        for k in x:
            rows.append(dict(key=k, beat=b, **stats(sub[k].values, c.dt)))
        sums.append(
            budgets(
                sub.assign(power=-sub.power, nativePower=-sub.nativePower),
                c.dt,
                folder,
                b,
            )
        )
    pd.DataFrame(rows).to_csv(folder / "beats.csv", index=False)
    pd.DataFrame(sums).to_csv(folder / "balance.csv", index=False)
