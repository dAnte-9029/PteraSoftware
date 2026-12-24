"""Parallel independent audits of a completed closed history."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, json
from diagnostics import build
from audit_states import audit


def summary(cfg, name, out):
    build(cfg, name, out)


if __name__ == "__main__":
    config, name, feed, dest = sys.argv[1:]
    cfg = dict(json.load(open(config)), feed=feed)
    out = Path(dest)
    out.mkdir()
    with ProcessPoolExecutor(2) as pool:
        tasks = [
            pool.submit(summary, cfg, name, out),
            pool.submit(audit, cfg, name, Path(feed), out),
        ]
        for t in tasks:
            t.result()
