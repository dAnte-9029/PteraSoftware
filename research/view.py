from analyze import read, R, Path, refs, np
import json


def encode(x):
    if isinstance(x, list):
        return [encode(v) for v in x]
    return round(1e6 * x)


frames = encode(json.loads(Path(".venv-a0/frames.json").read_text()))
assert len(frames) == 41 and all(
    len(pair[1]) == 41 + i for i, f in enumerate(frames) for pair in f
)
data = [
    frames,
    *[(-read(R / f"{w}3x6t40b2ja0.csv")[3]).tolist() for w in "FP"],
    refs["cycle"].tolist(),
]
(R / "flight.html").write_text(
    Path("research/view.html")
    .read_text()
    .replace("DATASET", json.dumps(data, separators=(",", ":")))
)
