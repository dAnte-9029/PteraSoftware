"""Extract decision-scale harmonic phases, independent checks and an offline plot."""

import json, sys, re, csv
from pathlib import Path
import numpy as np
import pandas as pd


def plot(out, data, n):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="1050" viewBox="0 0 1120 1050">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, t, color="#18354b", size=15):
        lines.append(
            f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="{size}" fill="{color}">{t}</text>'
        )

    text(45, 38, "双翼末拍  /  空气向翼为正  ·  横轴为曲柄相位 (°)", size=23)
    colors = ["#16649d", "#c44726", "#15846b"]
    for col, (w, x) in enumerate(data.items()):
        left = 76 + col * 555
        text(left, 76, w, size=22)
        q = max((k for k in x if re.fullmatch("Q[0-9]+A", k)), key=lambda k: x[k].std())
        p = "P" + q[1:-1]
        for row, (keys, title) in enumerate(
            [
                (["total", "drive", "shape"], "功率 W"),
                ([p, "shape", "res"], "投影与残差 W"),
                ([q, "v" + q[1:-1]], "主广义力与速度 / 各自 RMS"),
                (["tip", "twist", "rear"], "翼尖、弦角与后根 / 各自 RMS"),
            ]
        ):
            top = 120 + row * 233
            y = x[keys].to_numpy()
            if row >= 2:
                y = y / np.mean(y[:-1] ** 2, axis=0) ** 0.5
            lo = min(0, y.min())
            hi = max(0, y.max())

            def Y(t):
                return top + 145 * (hi - t) / (hi - lo)

            text(left, top - 15, title)
            for j in range(5):
                X = left + 110 * j
                lines.append(f'<path d="M{X} {top}v145" stroke="#dde6ed"/>')
                text(X - 8, top + 165, 90 * j)
            for z in [lo, hi]:
                text(left - 60, Y(z) + 5, f"{z:.2f}")
            lines.append(f'<path d="M{left} {Y(0)}h440" stroke="#7b8899"/>')
            for j, key in enumerate(keys):
                text(left + 145 * j, top + 189, key, colors[j])
                points = " ".join(
                    f"{left+i*440/n:.2f},{Y(v):.2f}" for i, v in enumerate(y[:, j])
                )
                lines.append(
                    f'<polyline points="{points}" fill="none" stroke="{colors[j]}" stroke-width="2"/>'
                )
    (out / "phase.svg").write_text("\n".join(lines + ["</svg>"]))


def main(cfg, src, out):
    root = Path(cfg["archive"])
    c = json.loads((root / "config.json").read_text())
    n = c["period"]
    s = pd.read_csv(out / "sensitivity.csv")
    # Guard machine-scale or invisible modes using the strongest comparable channel.
    phase = s[s.metric == "wave"].copy()
    for name, g in phase.groupby("case"):
        for pattern in [
            r".*Q\d+[AB]",
            r"v\d+",
            r"(?:P\d+[AB]?|drive|shape|total|res[AB]?|negative|z\d)",
        ]:
            rows = g[g.field.str.fullmatch(pattern)]
            for j in (3, 4):
                for h in range(1, 5):
                    weak = rows[rows[f"amp{j}_{h}"] <= 0.0001 * rows.level.max()]
                    for f in [0.5, 1, 2]:
                        phase.loc[weak.index, f"phase{j}_{h}_{f}"] = np.nan
    phase.to_csv(out / "phase.csv", index=False)
    audit = pd.read_csv(root / "audit/audit.csv")
    rigid = Path(c["rigid"])
    ra = pd.read_csv(rigid / "audit.csv")
    results = []
    plotdata = {}
    for label in ["R0"] + [w + "-" + tag for w in c["packages"] for tag in "FS"]:
        x = pd.read_csv(src / (label + ".csv"))
        folder = rigid / "0" if label == "R0" else root / label
        a = ra[ra["case"] == 0] if label == "R0" else audit[audit["case"] == label]
        np.testing.assert_array_equal(a.step if label == "R0" else a.source, x.source)
        with (folder / "steps.csv").open() as file:
            raw = np.array([float(row["power"]) for row in csv.DictReader(file)])
        t = pd.read_csv(folder / "steps.csv")
        e = abs(t.power.to_numpy() - raw)
        results.append(
            dict(
                case=label,
                count=len(a),
                start=t.stamp.iloc[0],
                end=t.stamp.iloc[-1],
                archiveAudit=abs(a.total if label == "R0" else a.sumPower).max(),
                parseMax=e.max(),
                parseStep=e.argmax(),
                normal=t.normalRel.max(),
                mirror=t.mirrorYRel.max(),
            )
        )
        if label.endswith("-F"):
            plotdata[label] = x.iloc[-n - 1 :]
            y = pd.read_csv(src / (label[:-1] + "S.csv"))
            np.testing.assert_array_equal(
                x.source.iloc[-2 * n - 1 :], y.source.iloc[-2 * n - 1 :]
            )
            for key in ["q", "tip", "twist", "rear", "slide", "beta"]:
                np.testing.assert_allclose(
                    x[key].iloc[-2 * n - 1 :],
                    y[key].iloc[-2 * n - 1 :],
                    atol=1e-11,
                    rtol=0,
                )
    pd.DataFrame(results).to_csv(out / "audit.csv", index=False)
    plot(out, plotdata, n)


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()), *map(Path, sys.argv[2:]))
