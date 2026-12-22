from run import case
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, json

if __name__ == "__main__":
    d = Path(sys.argv[1])
    out = sys.argv[2]
    tasks = []
    for label in ["W4", "W5"]:
        c = json.load(open(d / (label + ".json")))
        for f in [4, 5, 6]:
            tasks.append((out, c, f, 55, 360, 22, True, False, 10, False))
        tasks.append((out, c, 6, 40, 360, 10, True, False, 10, False))
        tasks.append((out, c, 4, 40, 360, 10, True, False, 10, False))
        tasks.append(
            (
                out,
                dict(c, label=label + "d", tau=c["tau"] * 2),
                6,
                55,
                360,
                10,
                True,
                False,
                10,
                False,
            )
        )
    tasks.append(
        (
            out,
            json.load(open(d / "W5thick.json")),
            5,
            55,
            360,
            10,
            True,
            False,
            10,
            False,
        )
    )
    with ProcessPoolExecutor(12) as pool:
        print(list(pool.map(case, tasks)))
