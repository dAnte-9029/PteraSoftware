"""Build a CSV from case archives without invoking solvers."""

from pathlib import Path
import numpy as np
import csv, json, sys


def export(root):
    with (root / "results.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "case",
                "nodes",
                "beams",
                "tri",
                "mass_kg",
                "tip_m",
                "peak_m",
                "compression_area_fraction",
                "residual",
                "stable_near_zero",
            ]
            + [f"f{i+1}_Hz" for i in range(6)]
        )
        for p in sorted(root.glob("*.npz")):
            if p.stem.startswith(("bench", "inertia", "driver")):
                continue
            with np.load(p) as z:
                s = json.loads(str(z["summary"]))
            ok = min(s["hz"]) > 0
            w.writerow(
                [
                    p.stem,
                    s["nodes"],
                    s["beams"],
                    s["tri"],
                    s["mass"],
                    s["tip"] if ok else "",
                    s["peak"] if ok else "",
                    s.get("compression", ""),
                    s.get("residual", ""),
                    int(ok),
                    *(s["hz"][:6] if ok else [""] * 6),
                ]
            )


if __name__ == "__main__":
    export(Path(sys.argv[1]))
