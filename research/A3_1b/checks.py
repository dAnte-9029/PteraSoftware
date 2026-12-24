"""Audit saved layers independently, without invoking the flow solver."""

import sys, json, csv
import numpy as np
from compare import read, cases, root, save, primary, rms
from continuous import window, check, peak, norm, S
from transfer import stencil, pull


def audit(cfg, out):
    n = cfg["period"]
    c = S(**cfg)
    ref = c.reference
    wind = np.array(c.flow) * ref["dt"]
    rng = np.random.default_rng(293)
    rows = []
    controls = []
    keys = []
    saved = {}
    for label, folder, m, start in cases(cfg):
        x = read(folder, m, n, start)
        saved[label] = x
        if start is None:
            continue
        with np.load(cfg["packages"][label[:-2]][0]) as f:
            z = window(dict(f), start, c.end)
        d = {
            name: np.load(folder / (name + ".npy"), mmap_mode="r")
            for name in "edge gamma release forces corners".split()
        }
        with (folder / "components.csv").open() as f:
            terms = list(csv.DictReader(f))
        assert len(terms) == 5 * len(x["step"])
        for key in x:
            if key.endswith("Rel"):
                check(
                    x[key],
                    (
                        1e-8
                        if key == "normalRel"
                        else 1e-7 if key.startswith("mirror") else 1e-9
                    ),
                )
        assert x["clearanceCap"].min() >= 1e-12
        for (
            field
        ) in "boundDeg boundStart boundEnd wakeDeg wakeStart wakeEnd transfer".split():
            check(x[field], 0)
        if label.endswith("-S"):
            other = label[:-1] + "F"
            for field in "source q beta sourceTime".split():
                check(x[field] - saved[other][field][n:], 0)
            for key in ["edge", "corners"]:
                check(
                    d[key][1:]
                    - np.load(root / other / (key + ".npy"), mmap_mode="r")[n + 1 :],
                    0,
                )
        check(d["release"] - d["gamma"].reshape(-1, 2, c.nc, c.ns)[:, :, -1], 0)
        check(np.array([x["oldest"][0], x["bdfPower"][0]]), 0)
        raw = np.stack([z["P0"], z["P1"]], 1).reshape(
            len(z["step"]), 2, -1, c.ns + 1, 3
        )
        te = raw[:, :, -1]
        expected = te + wind / 4
        expected[1:] -= np.diff(te, axis=0) / 4
        check(expected - d["edge"])
        for k in range(len(z["step"])):
            a = terms[5 * k : 5 * k + 5]
            assert all(
                (int(t["step"]), int(t["term"])) == (k, l) for l, t in enumerate(a)
            )
            gaps = []
            for field in "Fx Fy Fz Mx My Mz power".split():
                delta = sum(float(t[field]) for t in a) - x[field][k]
                check(delta, 1e-9)
                gaps.append(abs(delta))
            item = dict(
                case=label,
                source=start + k,
                releaseError=peak(expected[k] - d["edge"][k]),
                sumF=max(gaps[:3]),
                sumM=max(gaps[3:6]),
                sumPower=gaps[-1],
            )
            rows.append(item)
            if k % n not in (0, 1, n - 1, n // 4, n // 2, 3 * n // 4) and k != 2:
                continue
            details = dict(
                case=label,
                k=k,
                **{
                    key: x[key][k]
                    for key in ("source", "q", "beta", *primary, "bdfPower")
                },
            )
            for side in range(2):
                h = max(k - 1, 0)
                H = z["H"][z["order"][side]]
                R = z["rowToG"][side]
                for field, name in [("x", "P"), ("v", "V")]:
                    value = (H @ z[field][k]) @ R
                    if name == "P":
                        value += z["originG"][side]
                    check(value - z[name + str(side)][k])
                A, B, G = stencil(H, c.ns, k == 0)
                for key, value in zip("ABG", (A, B, G)):
                    check(value - z[key + str(side) + str(int(k == 0))])
                F = d["forces"][k].reshape(2, -1, 5, 3)[side]
                l, r, _ = pull((A, B, G), F)
                u, v = rng.normal(size=(2, len(l), 3))
                X, Y = [z["x"][j] @ R + z["originG"][side] for j in [k, h]]

                def displace(t):
                    return A @ (X + t * u) + B @ (Y + t * v) + G @ wind[None]

                eps = 1e-4
                U = (displace(eps) - displace(-eps)) / (2 * eps)
                diff = abs((l * u + r * v).sum() - (U * F.reshape(-1, 3)).sum())
                rel = (
                    diff / (x["forceScale"][k] * norm(U).max())
                    if x["forceScale"][k]
                    else diff
                )
                check(rel, 1e-9)
                details["fdAbs" + str(side)] = diff
                details["fdRel" + str(side)] = rel
            keys.append(details)
        idx = sorted(
            {int(r["k"]) for r in keys if r["case"] == label}
            | {
                j * n + func(x[key][j * n : (j + 1) * n])
                for j in range(m)
                for key in primary
                for func in (np.argmax, np.argmin)
            }
        )
        np.savez_compressed(
            out / (label + ".npz"),
            local=idx,
            **{key: z[key][idx] for key in ("step", "q", "P0", "P1", "V0", "V1")},
            **{key: value[idx] for key, value in d.items()},
        )
    for w in c.packages:
        with np.load(c.packages[w][0]) as f:
            z = dict(f)
        long, short = [window(z, start, c.end) for start in c.start]
        for key in "P0 P1 V0 V1 q beta x v".split():
            check(long[key][n:] - short[key], 0)
        for key in primary:
            for j in range(1, 4):

                def cycle(label, b, field=key):
                    return saved[label][field][(b - 1) * n : b * n]

                L = cycle(w + "-F", j + 1)
                s = cycle(w + "-S", j)
                rigid = cycle("R0", j + 1)
                for name, arr in dict(
                    history=L - s,
                    paired=L - s - rigid + cycle("R0", j),
                    late5=rigid - cycle("R0", 5),
                    late6=rigid - cycle("R0", 6),
                    seed=cycle("R1", j + 1) - rigid,
                    adjacent=L - cycle(w + "-F", j),
                ).items():
                    controls.append(
                        dict(
                            case=w,
                            field=key,
                            beat=j + 1,
                            control=name,
                            mean=arr.mean(),
                            rms=rms(arr),
                            maximum=peak(arr),
                            worst=abs(arr).argmax(),
                        )
                    )
    save(out, "audit", rows)
    save(out, "key", keys)
    save(out, "single", controls)


if __name__ == "__main__":
    out = root / sys.argv[1]
    out.mkdir()
    audit(json.loads((root / "config.json").read_text()), out)
