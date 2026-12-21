"""Recreate final cache stencil with native waveforms plus a fixed-grid dt pair."""
from run import run, R, csv

with open(R / "stencil.csv", "w") as f:
    for i, args in enumerate(
        [
            (6, 6, 89, 2, "P"),
            (6, 6, 89, 2, "F"),
            (7, 9, 103, 3, "F"),
            (7, 9, 103, 3, "P"),
            (7, 9, 103, 2, "F"),
            (7, 7, 101, 3, "F"),
            (6, 8, 88, 3, "F"),
            (6, 6, 178, 2, "P"),
            (6, 6, 45, 2, "P"),
        ]
    ):
        info = run(args)
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=info)
        if not i:
            w.writeheader()
        w.writerow(info)
        f.flush()
