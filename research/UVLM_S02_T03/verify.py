"""Validate only explicitly requested resources of a T02-based run."""

from pathlib import Path
import json, sys, subprocess
import numpy as np
import pandas as pd


def digest(path):
    with path.open("rb") as f:
        import hashlib

        return hashlib.file_digest(f, "sha256").hexdigest()


def selected(base, index, paths, prefix=""):
    wanted = {prefix + str(path): base / path for path in paths}
    found = {}
    with index.open() as f:
        for line in f:
            h, k = line.rstrip("\n").split(maxsplit=1)
            if k in wanted:
                if k in found:
                    raise ValueError("duplicate index entry")
                found[k] = h
    if found.keys() != wanted.keys():
        raise ValueError(("missing entries", wanted.keys() - found.keys()))
    for k, path in sorted(wanted.items()):
        if digest(path) != found[k]:
            raise ValueError(("hash", path))
        print(found[k], path)


def verify(cfg):
    p = Path(cfg["feed"])
    data = Path(cfg["source"])
    prior = Path(cfg["prior"])
    archive = Path(cfg["archive"])
    ref = Path(cfg["rigid"])
    baseline = json.load((p / "config.json").open())
    for k in ("branch", "end", "suffix", "data", "main", "mount", "body"):
        assert cfg[k] == baseline[k]
    git = ["git", "--no-optional-locks", "-C", str(data), "rev-parse", "HEAD"]
    assert subprocess.check_output(git, text=True).strip() == cfg["data"]
    c = json.load((archive / "config.json").open())
    rigid = json.load((ref.parent / "config.json").open())
    for key in ("frequency", "flow", "rho", "nu", "period", "nc", "ns", "dataBaseline"):
        assert c[key] == rigid[key]
    assert c["dataBaseline"] == cfg["data"]
    names = list(cfg["main"])
    first = c["start"][0]
    start, last = cfg["branch"], cfg["end"]
    assert first % c["period"] == last % c["period"] == 0 and last == c["end"]
    segments = range(first // c["period"], last // c["period"] + 1)
    cases = [w + cfg["suffix"] for w in names] + [cfg["fine"] + cfg["fineSuffix"]]
    keys = [w + ".npz" for w in names] + [
        u + "/" + s + ".npz" for u in cases for s in ["mesh", *map(str, segments)]
    ]
    selected(data, data / "server.sha256", keys)
    fields = "edge release gamma forces corners".split()
    for w in names:
        path = w + "-F"
        selected(
            archive,
            archive / "server.sha256",
            [
                path + "/" + f
                for f in [*(t + ".npy" for t in fields), "steps.csv", "components.csv"]
            ],
            "./",
        )
        selected(
            prior,
            prior.parent / "outputs.sha256",
            [path + s + ".csv" for s in ("", "-modes")],
            prior.resolve().relative_to(Path("../..").resolve()).as_posix() + "/",
        )
        t = pd.read_csv(archive / path / "steps.csv")
        np.testing.assert_array_equal(t.source, np.arange(first, last + 1))
        np.testing.assert_allclose(
            t.q, pd.read_csv(prior / (path + ".csv")).q, rtol=0, atol=1e-10
        )
        for f in fields:
            assert len(np.load(archive / path / (f + ".npy"), mmap_mode="r")) == len(t)
    inputs = [Path("private/config.json")]
    for w in names:
        paths = [
            ("feed", ["run.json", *[f"{i}.npz" for i in range(start + 1, last + 1)]]),
            (
                "summary",
                [
                    k + ".csv"
                    for k in "A C steps audit balance waves filmRegion".split()
                ],
            ),
            ("paired", ["A.csv", "C.csv", "phase.csv"]),
        ]
        for tag, files in paths:
            inputs.extend(Path("private") / (w + tag) / f for f in files)
    selected(p.parent, p / "outputs.sha256", inputs)
    selected(
        p.parent,
        p / "source.sha256",
        [
            "private/wake.so",
            "march.py",
            "coupling.py",
            "fluid.py",
            "screening.py",
            "diagnostics.py",
            "../A2/model.py",
            "../A3_1a/replay.py",
        ],
    )
    assert len(pd.read_csv(ref / "steps.csv")) >= last - first + 1
    for f in [
        ref / "steps.csv",
        ref.parent / "config.json",
        archive / "config.json",
        data / cfg["body"],
        p / "inputs.sha256",
        p / "source.sha256",
        p / "outputs.sha256",
    ]:
        print(digest(f), f)


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        verify(json.load(f))
