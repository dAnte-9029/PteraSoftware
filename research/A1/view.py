import json, sys
from pathlib import Path
import numpy as np
from interface import panels
from wing import drive
from sample import pin

root = Path(sys.argv[1])
with np.load(root / "S3_20.npz") as z:
    d = dict(z)
c = json.loads(str(d["config"]))
h, f, p = panels(c, d)
b = drive(c, np.arange(721) * np.pi / 360)[0]
payload = dict(
    c=c,
    pin=pin(c, np.arange(721) * np.pi / 360).tolist(),
    s=json.loads(str(d["summary"])),
    b=b.tolist(),
    panel=(h @ d["x"]).tolist(),
    faces=f.tolist(),
)
for k in ("x", "tr", "edges", "groups", "roots", "joints", "static", "plane", "modes"):
    payload[k] = d[k].tolist()
(root / "wing.html").write_text(
    Path("viewer.html.in")
    .read_text()
    .replace("__DATA__", json.dumps(payload, allow_nan=False)),
    encoding="utf8",
)
