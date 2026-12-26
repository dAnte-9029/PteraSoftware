"""Use T03's independently reconstructed fine mesh and cold history."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import fine
import incidence
import response
import validate
from chain import digest


def setup(cfg, name, angle):
    assert digest(__file__) == cfg["adapter"]
    assert cfg["fine"] == name
    original = cfg["coarse"]
    folder, w, p, body = fine.setup(original)
    c = p.c
    assert folder == Path(cfg["source"]) / (name + cfg["suffix"])
    assert c.fork == cfg["branch"] and cfg["end"] == c.fork + 2 * c.period
    fine.check(c.flow[1:])
    c.flow = c.flow[0] * incidence.frame(angle)[0]
    return folder, w, p, body


def worker(cfg, tag, mode, beats, cores):
    with (
        patch.object(incidence, "setup", setup),
        patch.object(response, "setup", setup),
        patch.object(validate, "setup", setup),
    ):
        if mode == "verify":
            validate.replay(cfg, tag, beats)
        elif mode in ("tablesA", "tablesC"):
            response.process(cfg, tag, mode[-1], beats, "all")
        else:
            incidence.run(cfg, tag, mode, beats, cores)


if __name__ == "__main__":
    path, tag, count, *modes = sys.argv[1:]
    cfg = json.loads(Path(path).read_text())
    assert len(modes) == len(set(modes)) and set(modes) <= set(cfg["cores"])
    assert 2 <= int(count) <= 4
    with ProcessPoolExecutor(len(modes)) as pool:
        jobs = [
            pool.submit(
                worker,
                cfg,
                tag,
                m,
                int(count) if m in ("C", "tablesC", "verify") else 2,
                cfg["cores"][m],
            )
            for m in modes
        ]
        for job in jobs:
            job.result()
