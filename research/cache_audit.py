"""Inspect the isolated validation directory, keeping the repository cache pristine."""
from pathlib import Path
import sys, json
import numpy as np
from analyze import save, read, R

d = Path(sys.argv[1])
cache = Path("validation/validation_convergence_cache.json")
old = json.loads(cache.read_text())
new = json.loads((d / cache).read_text())
assert new["_cache_version"] == old["_cache_version"] == 12
ref = next(iter(old["entries"])).split("|")[0]
keys = {k.split("|")[0] for k in new["entries"]} - {ref}
if len(keys) > 1:
    raise RuntimeError("Run in a fresh validation copy")
key = next(iter(keys), ref)
D = {}
rows = []
for k, v in old["entries"].items():
    _, W, B, AR, C, m = k.split("|")
    new_key = k.replace(ref, key)
    if new_key not in new["entries"]:
        continue
    curr = new["entries"][new_key]
    coeff = np.array(curr["coefficients"][0])
    load = np.array(curr["loads"][0])
    W = "P" if W == "True" else "F"
    B, AR, C = map(int, (B, AR, C))
    D[W, B, AR, C] = coeff
    dt = new["memos"][f"{key}|delta_time|{AR}|{C}"]
    s = int(new["memos"][f"{key}|cross_sections|{AR}|{C}|0|0"]) - 1
    name = f"{W}{C}x{s}t{round(1/(dt*3.3))}b{B}ja0"
    path = R / (name + ".csv")
    check = ""
    if path.exists():
        a = read(path)
        check = np.max(abs(np.trapezoid(a[1:7], x=a[0], axis=1) - load))
    rows.append(
        dict(
            case=name,
            ar=AR,
            dt_s=dt,
            cache_s=curr["solve_time"],
            max_dC_vs_repo=np.max(abs(coeff - v["coefficients"][0])),
            max_dF_vs_repo=np.max(abs(load[:3] - v["loads"][0][:3])),
            max_dM_vs_repo=np.max(abs(load[3:] - v["loads"][0][3:])),
            independent_max_dFM=check,
            **dict(zip(["CX", "CY", "CZ", "Cl", "Cm", "Cn"], coeff)),
        )
    )
save("cache_compare", rows)
print("old and current keys", ref, key, "matched", len(rows))
if len(rows) != 97:
    sys.exit("incomplete or changed convergence path")
r = D["F", 3, 3, 7]
ratios = []
for idx in [
    ("P", 3, 3, 7),
    ("F", 2, 3, 7),
    ("F", 3, 4, 7),
    ("F", 3, 3, 6),
    ("P", 2, 4, 6),
]:
    y = D[idx]
    ratio = abs(y - r) / (0.001 + 0.01 * np.maximum(abs(y), abs(r)))
    ratios.append(
        dict(
            wake=idx[0],
            cycles=idx[1],
            ar=idx[2],
            chord=idx[3],
            maximum=max(ratio),
            **dict(zip(["CX", "CY", "CZ", "Cl", "Cm", "Cn"], ratio)),
        )
    )
save("tolerance", ratios)
assert max(row["maximum"] for row in ratios[:-1]) <= 1
log = (d / "log").read_text()
assert "Traceback" not in log and "resolved" in log
summary = [
    line.strip("> ")
    for line in log.splitlines()
    if any(s in line for s in ("Lift RMS", "Lift Mean Absolute", "resolved "))
]
(R / "official.txt").write_text(
    f'original {ref}\nactive {key}\nmatched {len(rows)}\nlast invocation hits {log.count("Cache hit:")}\n'
    + "\n".join(summary)
    + "\n"
)
