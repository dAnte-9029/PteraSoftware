"""Schedule independent post-branch jobs with bounded CPU use."""

import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from fine import run
from tiles import install
from chain import digest, root


def worker(job):
    conf, mode, beats, cpus = job
    if cpus:
        os.sched_setaffinity(0, cpus)
        os.environ["WAKE_THREADS"] = str(len(cpus))
    install()
    cfg = json.load(open(conf))
    marker = root / (cfg["fine"] + "fine" + mode + ".json")
    key = {
        str(p): digest(p)
        for p in [
            __file__,
            "tiles.py",
            "tiled.cpp",
            "private/tiled.so",
            "fine.py",
            "chain.py",
            conf,
        ]
    }
    if marker.exists():
        assert json.load(open(marker)) == key
    else:
        with marker.open("x") as f:
            json.dump(key, f, indent=2)
    run(cfg, mode, beats)


if __name__ == "__main__":
    conf, beats, *modes = sys.argv[1:]
    assert set(modes) <= {"A", "C"} and len(set(modes)) == len(modes)
    cfg = json.load(open(conf))
    assert (root / (cfg["fine"] + "fineA") / f'{2*cfg["branch"]}.npz').is_file()
    subsets = json.loads(os.getenv("CPU_SETS", "{}"))
    with ProcessPoolExecutor(len(modes)) as pool:
        tasks = [
            pool.submit(worker, (conf, t, int(beats), subsets.get(t))) for t in modes
        ]
        for task in tasks:
            task.result()
