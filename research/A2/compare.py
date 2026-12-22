import numpy as np, csv, sys
from pathlib import Path


def history(path):
    z = np.genfromtxt(path / "history.csv", names=True, delimiter=",")
    return z[-int(path.name.split("_")[3]) :]


def compare(root):
    with (root / "comparison.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "vs",
                "tip_rms_mm",
                "torque_rms_Nm",
                "twist_rms_deg",
                "tip_max_mm",
                "slide_rms_mm",
                "peak_tension_change_pct",
            ]
        )
        for n in ("W4", "W5"):
            for freq in (4, 5, 6):
                p = root / f"{n}_{freq}_55_360_10"
                a = history(p)
                for h, N in [(55, 720), (40, 360)]:
                    q = root / f"{n}_{freq}_{h}_{N}_10"
                    b = history(q)[N // 360 - 1 :: N // 360]
                    err = np.sqrt(
                        sum((a["tip_" + k] - b["tip_" + k]) ** 2 for k in "xyz")
                    )
                    rms = lambda v: np.mean(v * v) ** 0.5
                    w.writerow(
                        [
                            p.name,
                            q.name,
                            1000 * rms(err),
                            rms(a["drive"] - b["drive"]),
                            np.rad2deg(rms(a["twist2"] - b["twist2"])),
                            1000 * max(err),
                            1000 * rms(a["slide"] - b["slide"]),
                            100 * (max(b["tension"]) / max(a["tension"]) - 1),
                        ]
                    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
