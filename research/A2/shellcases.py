from run import case
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, json

if __name__ == "__main__":
    tasks = []
    for n in ("W4", "W5"):
        c = json.load(open(Path(sys.argv[1]) / (n + ".json")))
        for D in (4e-6, 4e-5):
            for f in (5, 6):
                tasks.append(
                    (
                        sys.argv[2],
                        dict(c, label=n + ("B" if D < 1e-5 else "C"), D=D),
                        f,
                        55,
                        360,
                        10,
                        True,
                        False,
                        10,
                        False,
                    )
                )
    with ProcessPoolExecutor(8) as pool:
        print(list(pool.map(case, tasks)))
