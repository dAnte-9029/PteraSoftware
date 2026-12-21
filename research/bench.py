"""Isolated process measurements, including Python startup for batch wall times."""
import subprocess, tempfile, time, os, sys, json, csv
from pathlib import Path

if len(sys.argv) > 1:
    from run import case
    from numba.core.event import install_timer

    for i in range(int(sys.argv[1])):
        jit = []
        with install_timer("numba:compile", jit.append):
            info, a = case(3, 6, 60, 2, "F")
        print(
            json.dumps(dict(**info, jit_s=sum(jit), mean_N=-a[:-1, 3].mean())),
            flush=True,
        )
    sys.exit()
out = []
for label, cpus, width, count in [
    ("cold", ["12"], 1, 2),
    ("one", ["12"], 1, 4),
    ("two", ["12,14"], 3, 4),
    ("pair", ["12", "14"], 1, 2),
]:
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, NUMBA_NUM_THREADS=str(width))
        if label == "cold":
            env["NUMBA_CACHE_DIR"] = td
        t = time.perf_counter()
        ps = [
            subprocess.Popen(
                ["taskset", "-c", cpu, sys.executable, __file__, str(count)],
                env=env,
                stdout=subprocess.PIPE,
                text=True,
            )
            for cpu in cpus
        ]
        results = [p.communicate()[0] for p in ps]
        elapsed = time.perf_counter() - t
        assert all(p.returncode == 0 for p in ps)
        for cpu, result in zip(cpus, results):
            for i, line in enumerate(result.splitlines()):
                if line.startswith("{"):
                    out.append(
                        dict(
                            batch=label,
                            cpus=cpu,
                            seq=i,
                            wall_s=elapsed,
                            **json.loads(line),
                        )
                    )
with open("research/results/performance.csv", "w") as f:
    w = csv.DictWriter(f, lineterminator="\n", fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
