"""Create fictional inputs from the A1 public tutorial."""

import sys, json
from pathlib import Path

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
c = json.loads(Path("../A1/example.json").read_text())
for k in ["gap", "incidence", "floor", "zeta", "mount"]:
    del c[k]
c.update(label="Demo4", front=0.002, ball=0.00035, bond=2.0, tau=0.0006, C=13500.0)
(root / "W4.json").write_text(json.dumps(c, indent=2))
c["label"] = "Demo5"
c["ribs"].insert(1, [0.08, 0.1])
(root / "W5.json").write_text(json.dumps(c, indent=2))
