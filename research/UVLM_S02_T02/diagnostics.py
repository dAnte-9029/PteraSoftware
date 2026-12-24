"""Independent same-phase budgets for archived and closed histories."""

from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from work import split, dot
from fluid import check, norm, peak
from coupling import Port

rms = lambda x: np.sqrt(np.mean(np.square(x), axis=0))


def records(folder, start, end):
    out = []
    for i in range(start + 1, end + 1):
        with np.load(folder / f"{i}.npz") as z:
            out.append({k: z[k] for k in z.files if k not in ["beam", "film", "trace"]})
    return {k: np.stack([d.get(k, np.nan) for d in out]) for k in out[0]}


def build(cfg, name, out):
    from types import SimpleNamespace as S

    a = Path(cfg["archive"])
    c = S(**json.load(open(a / "config.json")))
    c.dt = c.reference["dt"]
    c.flow = np.asarray(c.flow)
    start, end = cfg["branch"], cfg["end"]
    n = c.period
    first = start - c.start[0]
    ix = slice(first, first + end - start + 1)
    folder = Path(cfg["source"]) / (name + cfg["suffix"])
    m = dict(np.load(folder / "mesh.npz"))
    with np.load(Path(cfg["source"]) / (name + ".npz")) as z:
        port = Port(c, z)
    prior = (
        pd.read_csv(Path(cfg["prior"]) / (name + "-F.csv"))
        .iloc[ix]
        .reset_index(drop=True)
    )
    source = a / (name + "-F")
    saved = pd.read_csv(source / "steps.csv").iloc[ix].reset_index(drop=True)
    ref = pd.read_csv(Path(cfg["rigid"]) / "steps.csv").iloc[ix].reset_index(drop=True)
    orig = {}
    for k in range(start // n, end // n + 1):
        with np.load(folder / f"{k:02}.npz") as z:
            for key, col in [
                ("x", "Xt"),
                ("vel", "V"),
                ("angle", "phi"),
                *[
                    (t, t)
                    for t in [
                        "root",
                        "energy",
                        "U",
                        "loss",
                        "acc",
                        "beta",
                        "rate",
                        "q",
                        "slide",
                    ]
                ],
            ]:
                orig.setdefault(key, []).append(
                    z[col][-2:] if k == start // n else z[col]
                )
    orig = {k: np.concatenate(v) for k, v in orig.items()}
    orig["F"] = np.load(source / "forces.npy", mmap_mode="r")[
        first - 1 : first + end - start + 1
    ]
    z = records(Path(cfg["feed"]), start, end)
    check(z["step"] - np.arange(start + 1, end + 1))
    check(z["time"] - z["step"] * c.dt)
    check(z["q"] - prior.q.to_numpy()[1:])
    check(z["beta"] - prior.beta.to_numpy()[1:])
    check(z["prev"] - np.concatenate([orig["vel"][1:2], z["vel"][:-1]]))
    closed = {k: np.concatenate([v[:2], z[k]]) for k, v in orig.items()}
    diags = pd.DataFrame({k: v for k, v in z.items() if v.ndim == 1})
    diags.to_csv(out / "steps.csv", index=False)
    for key in ["lin", "ang"]:
        check(z[key], 1e-5)
    data = {}
    for case, o in [("A", orig), ("C", closed)]:
        D = series(c, m, port, o, z if case == "C" else None, cfg["main"][name])
        D["step"] = np.arange(start, end + 1)
        if case == "A":
            D["nativePower"] = saved.bdfPower
            for k in ["thrust", "Fz", "My", "power"]:
                check(D[k] - saved[k].to_numpy(), 1e-8)
            for k in [
                "drive",
                "shape",
                "tip",
                "twist",
                "rear",
                "slide",
                "res",
                *[
                    f"{t}{i}{s}"
                    for t, s in [("Q", "A"), ("Q", "B"), ("P", ""), ("v", "")]
                    for i in range(1, 11)
                ],
            ]:
                check(D[k] - prior[k].to_numpy(), 1e-8)
        else:
            D["nativePower"] = np.r_[saved.bdfPower.iloc[0], z["nativePower"]]
            for k in ["thrust", "Fz", "My", "power", "rootPower", "material"]:
                check(D[k][1:] - z[k], 1e-8)
        data[case] = pd.DataFrame(D)
        data[case].to_csv(out / (case + ".csv"), index=False)
    summary(data, ref, n, c.dt, out)
    return data


def series(c, m, port, o, z, main):
    x, v = o["x"], o["vel"]
    R = Rotation.from_euler("y", o["beta"][:, None]).as_matrix()
    w = o["rate"][:, None] * [0, 1, 0]
    drive, rel = split(x, v[:, :, :3], w)
    r = rel @ R
    free = m["free"]
    phi = m["modes"]
    M = m["M"]
    basis = np.zeros((*free.shape, len(m["hz"])))
    basis[free] = phi
    velocity = np.concatenate([r, (v[:, :, 3:] - w[:, None]) @ R], 2)
    modal = velocity[:, free] @ (M[free, None] * phi)
    surface = port.H @ (x @ R)
    j = round(0.75 * c.ns)
    ch = surface[:, -1 - c.ns + j] - surface[:, j]
    F = o["F"][1:]
    T = F.sum((1, 2))
    moment = 0.0
    D = dict(
        q=o["q"][1:],
        beta=o["beta"][1:],
        tip=surface[1:, c.ns, 2],
        twist=np.arctan2(ch[1:, 2], ch[1:, 1]),
        rear=(o["angle"] - o["beta"])[1:],
        slide=o["slide"][1:],
        thrust=-T[:, 0],
        Fz=T[:, 2],
    )
    for i in range(5):
        D["thrust" + str(i)] = -F[:, :, i, 0].sum(1)
        D["Fz" + str(i)] = F[:, :, i, 2].sum(1)
    QA = QB = 0.0
    for j, (a, b, g) in enumerate(port.maps):
        sl = slice(j * c.ns * c.nc, (j + 1) * c.ns * c.nc)
        f = F[:, sl].reshape(len(F), -1, 3)
        point = (
            (a @ x[1:] + b @ x[:-1]) @ port.T[j] + port.origin[j] + g * (c.dt * c.flow)
        )
        moment += np.cross(point, f).sum(1)
        if z is not None:
            check(
                point[1:]
                - z["points"][:, :, sl].transpose(0, 2, 1, 3).reshape(len(F) - 1, -1, 3)
            )
        f = f @ port.T[j].T
        for key, field in [("drive", drive), ("shape", rel), ("power", v[:, :, :3])]:
            D[key] = D.get(key, 0) + dot(f, a @ field[1:] + b @ field[:-1])
        for mat, idx, tag in [(a, slice(1, None), "A"), (b, slice(None, -1), "B")]:
            force = mat.T @ f
            Q = (force @ R[idx]).reshape(len(F), -1) @ basis[:, :3].reshape(
                -1, phi.shape[1]
            )
            if tag == "A":
                QA += Q
            else:
                QB += Q
        if j == 0:
            lag = b.T @ f
            D["material"] = dot((a + b).T @ f, v[1:, :, :3])
            D["lagPower"] = dot(lag, v[:-1, :, :3] - v[1:, :, :3])
    D["My"] = moment[:, 1]
    check(D["power"] - D["drive"] - D["shape"], 1e-8)
    P = QA * modal[1:] + QB * modal[:-1]
    D["res"] = D["shape"] - P.sum(1)
    for i in range(phi.shape[1]):
        for k, u in [("Q%dA", QA), ("Q%dB", QB), ("P%d", P), ("v%d", modal[1:])]:
            D[k % (i + 1)] = u[:, i]
    zero = abs(m["hz"]) < 0.01
    D.update(
        Qzero=norm(QA[:, zero]), vzero=norm(modal[1:, zero]), Pzero=P[:, zero].sum(1)
    )
    for i in range(1, main):
        node = (M * basis[:, :, i - 1] ** 2).sum(1).argmax()
        D["local" + str(i)] = ((x @ R - m["x"])[1:, node] * basis[node, :3, i - 1]).sum(
            1
        ) / norm(basis[node, :3, i - 1])
    rr = o["root"][1:].copy()
    roots = m["roots"]
    rr[:, free[roots]] = 0
    D["rootPower"] = dot(rr, v[1:, roots])
    D["front"] = rr[:, 0, 4]
    for j in range(2):
        for k in range(6):
            D[f"root{j}_{k}"] = rr[:, j, k]
    force = np.zeros_like(v[1:])
    force[:, roots] = rr
    D["received"] = np.zeros(len(F))
    D["couple"] = np.zeros(len(F))
    if z is not None:
        force[1:, :, :3] += z["load"]
        actual = dot(z["load"], v[2:, :, :3])
        D["received"][1:] = actual
        D["couple"][1:] = actual - D["material"][1:]
        D["material"][1:] = actual
        check(D["couple"][1:] - z["couplePower"], 1e-9)
        check(D["lagPower"][1:] - z["historyPower"], 1e-9)
        D["appliedShape"] = np.r_[0.0, dot(z["load"], rel[2:])]
        D["appliedDrive"] = np.r_[0.0, dot(z["load"], drive[2:])]
        D["pointGap"] = np.r_[0.0, D["power"][1:] / 2 - actual]
        applied = (z["load"] @ R[2:]).reshape(len(F) - 1, -1) @ basis[:, :3].reshape(
            -1, phi.shape[1]
        )
        for i in range(phi.shape[1]):
            D[f"appliedQ{i+1}"] = np.r_[0.0, applied[:, i]]
    else:
        D["material"] = D["power"] / 2
    linear = force[:, :, :3].sum(1)
    torque = (np.cross(x[1:], force[:, :, :3]) + force[:, :, 3:]).sum(1)

    def momentum(a, b):
        return (np.cross(a, b[:, :, :3]) + b[:, :, 3:]).sum(1)

    diff = M * o["acc"][1:] - force
    D.update(lin=norm(diff[:, :, :3].sum(1)), ang=norm(momentum(x[1:], diff)))
    for key, arr in [
        ("f", linear),
        ("m", torque),
        ("p", (M * v)[:, :, :3].sum(1)[1:]),
        ("h", momentum(x, M * v)[1:]),
    ]:
        for i in range(3):
            D[key + str(i)] = arr[:, i]
    D["inertia"] = dot(M * o["acc"][1:], v[1:]) * c.dt
    for key in ["energy", "U", "loss"]:
        D[key] = o[key][1:]
    check(D["energy"] - 0.5 * dot(v[1:], M * v[1:]), 1e-10)
    return D


def summary(data, ref, n, dt, out):
    rows = []
    budgets = []
    turns = []
    gains = []
    for b in range((len(data["A"]) - 1) // n):
        sl = slice(b * n, (b + 1) * n + 1)
        A, C = [v.iloc[sl].reset_index(drop=True) for v in data.values()]
        R = ref.iloc[sl].thrust.to_numpy()[:-1].mean()
        a, c = [x.thrust.to_numpy()[:-1].mean() for x in (A, C)]
        gains.append(dict(beat=b + 1, R0=R, A=a, C=c, retained=(c - R) / (a - R)))
        for key in A.columns.intersection(C.columns):
            arr = [v[key].to_numpy() for v in (A, C)]
            for tag, u in zip(["A", "C", "delta"], [*arr, arr[1] - arr[0]]):
                y = u[:-1]
                row = dict(
                    beat=b + 1,
                    case=tag,
                    field=key,
                    mean=y.mean(),
                    rms=rms(y),
                    low=y.min(),
                    high=y.max(),
                    imin=y.argmin(),
                    imax=y.argmax(),
                    integral=np.trapezoid(u, dx=dt),
                )
                coeff = np.fft.rfft(y) * 2 / n
                for h in range(1, 5):
                    amp = abs(coeff[h])
                    row["amp" + str(h)] = amp
                    row["phase" + str(h)] = (
                        np.angle(coeff[h], deg=True)
                        if amp > max(1e-9, 0.01 * rms(y))
                        else np.nan
                    )
                row["rest"] = np.sqrt(
                    np.sum(abs(coeff[5:-1]) ** 2) / 2 + abs(coeff[-1]) ** 2 / 4
                )
                rows.append(row)
        for tag, x in zip(["A", "C"], [A, C]):
            for i in [0, 1, 5, 10, n // 4, 3 * n // 4, n]:
                turns.append(dict(beat=b + 1, case=tag, phase=i, **x.iloc[i].to_dict()))
            y = x.iloc[1:]
            root = y.rootPower.to_numpy() * dt
            air = y.received.to_numpy() * dt
            loss = y.loss.to_numpy()
            dK = np.diff(x.energy)
            dU = np.diff(x.U)
            res = root + air - loss - dK - dU
            inertia = y.inertia.to_numpy()
            scale = (abs(root) + abs(air)).sum()
            row = dict(
                beat=b + 1,
                case=tag,
                root=root.sum(),
                air=air.sum(),
                loss=loss.sum(),
                dK=dK.sum(),
                dU=dU.sum(),
                scale=scale,
                error=res.sum(),
                relative=res.sum() / scale,
                absResidual=abs(res).sum(),
                maxResidual=peak(res),
                worst=int(y.step.iloc[abs(res).argmax()]),
                kinDefect=(inertia - dK).sum(),
                intDefect=(res - inertia + dK).sum(),
                linMax=y.lin.max(),
                angMax=y.ang.max(),
                trapError=np.trapezoid(x.rootPower + x.received, dx=dt)
                - loss.sum()
                - dK.sum()
                - dU.sum(),
            )
            for key, force in [("p", "f"), ("h", "m")]:
                p = x[[key + str(i) for i in range(3)]].to_numpy()
                f = x[[force + str(i) for i in range(3)]].to_numpy()
                residual = norm(p[-1] - p[0] - dt * f[1:].sum(0))
                row[key + "Impulse"] = residual
                row[key + "Rel"] = residual / (dt * norm(f[1:]).sum())
                row[key + "Trap"] = norm(p[-1] - p[0] - np.trapezoid(f, dx=dt, axis=0))
            budgets.append(row)
            pd.DataFrame(
                dict(
                    step=y.step,
                    root=root,
                    air=air,
                    loss=loss,
                    dK=dK,
                    dU=dU,
                    error=res,
                    cumulative=res.cumsum(),
                )
            ).to_csv(out / f"{tag}{b+1}-budget.csv", index=False)
    for key, values in [
        ("waves", rows),
        ("balance", budgets),
        ("turns", turns),
        ("gains", gains),
    ]:
        pd.DataFrame(values).to_csv(out / (key + ".csv"), index=False)


if __name__ == "__main__":
    config, name, feed, dest = sys.argv[1:]
    out = Path(dest)
    out.mkdir()
    build(dict(json.load(open(config)), feed=feed), name, out)
