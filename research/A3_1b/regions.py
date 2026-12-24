"""Rebuild point loads and induced velocities without solving for circulation."""

import hashlib, json, sys
from pathlib import Path
import numpy as np
from compare import root, cases, pairs, read, save, rms
from continuous import mapped, S, window, check, norm, peak

fields = "thrust Fy Fz Mx My Mz power".split()


def query(p, k, d, c):
    ref = c.reference

    def rings(nodes, g, age, initial):
        result = np.zeros_like(p)
        for j, a in enumerate(nodes):
            b = nodes[(j + 1) % 4]
            length = norm(b - a)
            rc2 = (
                np.maximum(initial[j], length * ref["floor"]) ** 2
                + 4 * ref["lamb"] * (c.nu + ref["squire"] * abs(g)) * age
            )
            for i, point in enumerate(p):
                u, v = a - point, b - point
                cross = np.cross(u, v)
                num = ((u / norm(u)[:, None] - v / norm(v)[:, None]) * (a - b)).sum(1)
                coeff = g * num / (4 * np.pi * ((cross**2).sum(1) + rc2 * length**2))
                result[i] += (cross * coeff[:, None]).sum(0)
        return result

    te = np.zeros(len(d["gamma"][k]))
    te.reshape(2, -1, c.ns)[:, -1] = ref["core"]
    ans = rings(d["corners"][k][[3, 0, 1, 2]], d["gamma"][k], 0, [0, 0, 0, te])
    if k:
        age = np.arange(k + 1) * c.dt
        grid = (
            d["edge"][np.maximum(1, k - np.arange(k + 1))]
            + age[:, None, None, None] * c.flow
        )
        nodes = [
            a.reshape(-1, 3)
            for a in (
                grid[1:, :, 1:],
                grid[:-1, :, 1:],
                grid[:-1, :, :-1],
                grid[1:, :, :-1],
            )
        ]
        ans += rings(
            nodes,
            d["release"][:k][::-1].flatten(),
            np.repeat(age[1:], 2 * c.ns),
            [ref["core"]] * 4,
        )
    return ans


def zones(c, z):
    ns = c.ns
    order = np.arange((ns + 1) * (c.nc + 1)).reshape(-1, ns + 1)
    assert np.array_equal(z["order"], np.stack([order.ravel(), order[:, ::-1].ravel()]))
    mark = np.isin(order, c.vertices)
    direct = np.isin(z["faces"], c.vertices).any(1).reshape(c.nc, ns)
    assert np.array_equal(
        direct, mark[1:, 1:] | mark[:-1, 1:] | mark[1:, :-1] | mark[:-1, :-1]
    )
    pad = np.pad(direct, 1)
    close = np.logical_or.reduce(
        [pad[i : i + c.nc, j : j + ns] for i, j in np.ndindex(3, 3)]
    )
    zone = np.where(direct, 0, np.where(close, 1, 2))
    rows = []
    for side in range(2):
        m = mark[:, ::-1] if side else mark
        v = np.concatenate([m[1:] | m[:-1], m[-1:]])
        for i, j in np.ndindex(direct.shape):
            col = ns - 1 - j if side else j
            hits = [
                v[i, j + 1] or v[i + 1, j + 1],
                v[i, j] or v[i, j + 1],
                v[i, j] or v[i + 1, j],
                v[i + 1, j] or v[i + 1, j + 1],
                direct[i, col],
            ]
            rows.append(
                dict(
                    side=side,
                    row=i,
                    column=j,
                    material=col,
                    zone=zone[i, col],
                    release=j if i == c.nc - 1 and hits[3] else -1,
                    **dict(zip("right front left back cp".split(), hits)),
                )
            )
    return (
        np.array([r["zone"] for r in rows]),
        np.array([r["material"] for r in rows]),
        rows,
    )


def main(cfg, out):
    c = S(**cfg)
    c.dt = c.reference["dt"]
    c.flow = np.asarray(c.flow)
    n = c.period
    audits = []
    motion = []
    samples = []
    parts = []
    span = []
    paths = {}
    for label, folder, m, start in cases(cfg):
        print(label, flush=True)
        x = read(folder, m, n, start)
        path, digest = cfg["packages"][label[:-2]] if start else (c.input, c.sha256)
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
        with np.load(path) as f:
            z = dict(f)
        if start:
            original = z
            z = window(z, start, c.end)
            for key, col in [
                ("step", "source"),
                ("q", "q"),
                ("beta", "beta"),
                ("t", "sourceTime"),
            ]:
                check(z[key] - x[col], 0)
            for j in range(1, m):
                for key in ["P0", "V0"]:
                    u = z[key][j * n : (j + 1) * n] - z[key][(j - 1) * n : j * n]
                    motion.append(
                        dict(
                            case=label,
                            beat=j + 1,
                            key=key,
                            rms=rms(norm(u)),
                            maximum=norm(u).max(),
                        )
                    )
        zone, station, rows = zones(c, z)
        if not paths:
            save(out, "map", rows)
            baseline = rows
        assert rows == baseline
        d = {
            name: np.load(folder / (name + ".npy"), mmap_mode="r")
            for name in "edge release corners gamma induced forces".split()
        }
        assert all(len(a) == m * n + 1 and np.isfinite(a).all() for a in d.values())
        path = out / (label + ".npy")
        paths[label] = path
        loads = np.lib.format.open_memmap(
            path, mode="w+", dtype=float, shape=(*d["forces"].shape[:-1], len(fields))
        )
        for k, F in enumerate(d["forces"]):
            j = k if start else k % n
            h = max(k - 1, 0) if start else (k - 1) % n if k else 0

            def points(key, offset):
                return np.concatenate(
                    [
                        mapped(z[key + s][j], z[key + s][h], c, k == 0, offset)
                        for s in "01"
                    ]
                )

            P = points("P", c.dt * c.flow)
            U = points("V", 0)
            corners = d["corners"][k]
            check(
                P[:, :4]
                - (corners + np.roll(corners, 1, axis=0)).transpose(1, 0, 2) / 2
            )
            loads[k] = np.concatenate(
                [F * [-1, 1, 1], np.cross(P, F), (U * F).sum(2, keepdims=True)], 2
            )
            if start and (k % n in (0, 1, n - 1, n // 4, n // 2, 3 * n // 4) or k == 2):
                ix = np.flatnonzero(original["step"] == start + k).item()
                for key in ("P0", "P1", "V0", "V1", "q", "beta"):
                    check(original[key][ix] - z[key][k], 0)
                cp = P[[0, len(P) // 2, -1], 4]
                err = peak(query(cp, k, d, c) - d["induced"][k])
                check(err, 1e-9)
                samples.append(
                    dict(
                        case=label,
                        k=k,
                        step=start + k,
                        position=ix,
                        q=z["q"][k],
                        error=err,
                    )
                )
        loads.flush()
        target = np.stack([x[key] for key in fields], 1)
        check(loads.sum((1, 2)) - target, 1e-9)
        np.save(out / (label + "-target.npy"), target)
    for a, b in pairs(cfg):
        for tag in ("-F", "-S"):
            paths[a + "_" + b + tag] = (a + tag, b if b == "R0" else b + tag)

    def target(key):
        return np.load(out / (key + "-target.npy"))

    for label, path in paths.items():
        if isinstance(path, tuple):
            a, b = path
            u, v = [np.load(paths[key], mmap_mode="r") for key in path]
            expected = target(a) - target(b)[: len(u)]
        else:
            u = np.load(path, mmap_mode="r")
            v = None
            expected = target(label)
        for j in range((len(u) - 1) // n):
            sl = slice(j * n, (j + 1) * n + 1)
            y = u[sl] if v is None else u[sl] - v[sl]
            for idx, count, table, kind in [
                (zone, 3, parts, "zone"),
                (station, c.ns, span, "span"),
            ]:
                sums = np.zeros_like(expected[sl])
                for i in range(count):
                    local = y[:, idx == i]
                    series = local.sum((1, 2))
                    sums += series
                    ab = np.abs(local[:-1]).sum((1, 2)).mean(0)
                    for l, key in enumerate(fields):
                        signal = series[:-1, l]
                        table.append(
                            dict(
                                case=label,
                                beat=j + 1,
                                index=i,
                                field=key,
                                mean=signal.mean(),
                                absoluteTerms=ab[l],
                                absoluteNet=abs(signal).mean(),
                                rms=rms(signal),
                                integral=np.trapezoid(series[:, l], dx=c.dt),
                            )
                        )
                delta = sums - expected[sl]
                check(delta, 1e-9)
                for l, key in enumerate(fields):
                    audits.append(
                        dict(
                            case=label,
                            beat=j + 1,
                            kind=kind,
                            field=key,
                            error=peak(delta[:, l]),
                            step=j * n + abs(delta[:, l]).argmax(),
                        )
                    )
    for name, rows in [
        ("partition", parts),
        ("span", span),
        ("closure", audits),
        ("motion", motion),
        ("samples", samples),
    ]:
        save(out, name, rows)


if __name__ == "__main__":
    out = root / sys.argv[1]
    out.mkdir()
    main(json.loads((root / "config.json").read_text()), out)
