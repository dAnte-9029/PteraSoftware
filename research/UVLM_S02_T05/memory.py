"""Fixed-step history forks on the T04 checkpoint format. Use one process per fork."""

import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicSpline

import chain
import march
from fine import replay_step
from fluid import S, check, finite, peak, lattice
from history import stack
from incidence import setup
from model import exp, log, ry
from tiles import install
from validate import inspect_state
from wing import drive


def pulse(t, duration, amplitude):
    """Integral in seconds, fractional frequency change, and its derivative."""
    if not duration > 0 or not 0 <= amplitude < 1:
        raise ValueError("invalid pulse")
    if t <= 0 or t >= duration:
        return 0.0, 0.0, 0.0
    omega = 2 * np.pi / duration
    a = omega * t
    # Positive polynomial avoids cancellation near either endpoint.
    u = 2 * np.sin(a / 2) ** 2
    integral = u * u * (1 - u / 3) / omega
    s = np.sin(a)
    return (
        amplitude * integral,
        amplitude * s**3,
        amplitude * 3 * omega * s * s * np.cos(a),
    )


class Schedule:
    def __init__(self, start, count, margin, amplitude):
        if not (margin >= 4 and count > 2 * margin):
            raise ValueError("allow a common acceleration stencil")
        self.start, self.count, self.margin, self.amplitude = (
            start,
            count,
            margin,
            amplitude,
        )

    def sample(self, i, c, w):
        offset, df, slope = pulse(
            (i - self.start - self.margin) * c.dt,
            (self.count - 2 * self.margin) * c.dt,
            self.amplitude,
        )
        freq = c.frequency * (1 + df)
        q = ((i * c.dt + offset) * c.frequency - 1) * 2 * np.pi
        beta, rate, acceleration = drive(
            w.c, q, 2 * np.pi * freq, 2 * np.pi * c.frequency * slope
        )
        return dict(
            q=q,
            beta=beta,
            rate=rate,
            driveAcc=acceleration,
            hz=freq,
            hzRate=c.frequency * slope,
            warp=offset / c.dt,
        )

    def __call__(self, i, c, w):
        u = self.sample(i, c, w)
        return u["q"], u["beta"], u["rate"]


def load(file):
    with np.load(file) as z:
        return dict(z)


def accepted(z, i, c):
    assert not march.invalid(z)
    finite(z["F"], z["x"], z["vel"], z["acc"], z["gamma"])
    for key, tol in [
        ("normalRel", 1e-8),
        ("mirror", 1e-7),
        ("wrench", 1e-9),
        ("workError", 1e-9),
    ]:
        check(z[key], tol)
    return inspect_state(z, i, c)


def base(cfg, job):
    tag = job["tag"]
    name, angle, _ = cfg["cases"][tag]
    folder, w, port, body = setup(cfg, name, angle)
    c = port.c
    start = c.fork + job["offset"] * c.period
    src = Path(job["base"])

    def ref(i):
        return src / (tag + ("C" if i > c.fork else "A")) / f"{i}.npz"

    # Recreate the original order of floating-point convection, including startup.
    history = stack(
        (ref(i) for i in range(c.first, start + 1)), ["release", "edge", "shift"]
    )
    check(history["shift"] - c.dt * c.flow)
    edge = history["edge"][::-1].transpose(1, 0, 2, 3).copy()
    edge[:, -1] = edge[:, -2]
    grid = edge.copy()
    for j in range(len(history["shift"]) - 1, 0, -1):
        grid[:, j:] += c.dt * c.flow
    check(grid - edge - np.arange(grid.shape[1])[None, :, None, None] * c.dt * c.flow)
    z = load(ref(start))
    accepted(z, start, c)
    prev = load(ref(start - 1))
    check(prev["vel"] - z["prev"])
    check(prev["gamma"].reshape(2, c.nc, c.ns)[:, -1] - history["release"][-2], 0)
    check(lattice(z["surface"], prev["surface"], c).points - z["points"])
    w.restore({k: z[k] for k in w.save()})
    h = S(
        grid=grid,
        release=history["release"],
        **{k: z[k] for k in ("x", "vel", "points", "surface", "gamma")},
    )
    return S(w=w, h=h, c=c, port=port, body=body, start=start, ref=ref, folder=folder)


class PathMotion:
    """Interpolate a single continuous reference, retaining exact knot states."""

    def __init__(self, b, count):
        self.start = b.start
        p = stack(
            (b.ref(i) for i in range(b.start, b.start + count + 1)),
            ["x", "r", "angle", "beta"],
        )
        self.p = p
        a = np.arange(count + 1)
        self.r0 = p["r"][0]
        rv = log((p["r"] @ self.r0.transpose(0, 2, 1)).reshape(-1, 3, 3)).reshape(
            p["x"].shape
        )
        if np.linalg.norm(rv, axis=2).max() >= np.pi - 0.01:
            raise ValueError("rotation chart boundary")
        self.rot = CubicSpline(a, rv)
        self.x = CubicSpline(a, p["x"])
        self.angle = CubicSpline(a, np.unwrap(p["angle"]))
        check(self.x(a) - p["x"])
        check(exp(self.rot(a).reshape(-1, 3)).reshape(p["r"].shape) @ self.r0 - p["r"])
        print(
            "interpolation",
            peak(self.x(a[1:-1], 1) - (p["x"][2:] - p["x"][:-2]) / 2) / b.c.dt,
            flush=True,
        )

    def at(self, b, i, u):
        j = i - self.start
        if not u["warp"]:
            z = self.p if j < len(self.p["x"]) else load(b.reference(i))
            return tuple(z[k][j] if z is self.p else z[k] for k in ("x", "r", "angle"))
        s = j + u["warp"]
        assert 0 < s < len(self.p["x"]) - 1
        x = self.x(s)
        r = exp(self.rot(s)) @ self.r0
        angle = float(self.angle(s))
        a, d = b.w.roots
        r[a] = ry(u["beta"])
        r[d] = ry(angle)
        return x, r, angle


def prescribed(b, i, u, motion):
    w, h, c = b.w, b.h, b.c
    x, r, angle = motion.at(b, i, u)
    a, d = w.roots
    check(x[a])
    check(x[d, [0, 2]])
    check(r[a] - ry(u["beta"]))
    check(r[d] - ry(angle))
    delta = np.c_[x - w.x, log(r @ w.r.transpose(0, 2, 1))]
    v = (1.5 * delta - 0.5 * w.delta) / c.dt
    acc = (1.5 * v - 2 * w.vel + 0.5 * w.prev) / c.dt
    g, _, o = w.system(x, r, c.dt)
    w.restore(
        dict(x=x, r=r, vel=v, prev=w.vel, delta=delta, time=i * c.dt, angle=angle)
    )
    z = replay_step(i, w, b.port, b.body, h, dict(film=o["film"], err=0.0))
    del z["sourceResidual"]
    # Distributed constraint demand, never interpreted as a driven root reaction.
    required = g + w.M * acc
    z.update(w.save())
    z.update(
        acc=acc,
        U=o["U"],
        loss=o["loss"],
        film=o["film"],
        required=required,
        energy=0.5 * np.sum(w.M * v * v),
        slide=x[d, 1] - w.c["rear"],
    )
    return z


def regression(b, clock):
    old = b.w.save()
    h = b.h
    with patch.object(march, "clock", clock):
        for i in range(b.start + 1, b.start + 3):
            z = march.attempt(b.w, h, b.port, b.body, i, True, 1e-7, True, None)
            ref = load(b.ref(i))
            errors = {
                k: peak(z[k] - ref[k])
                for k in "q beta rate x r vel acc root delta prev angle edge points gamma release F power My".split()
            }
            print("zero", i, errors, flush=True)
            for k, v in errors.items():
                check(v, 1e-7 if k in ("acc", "root", "power") else 1e-9)
            accepted(z, i, b.c)
            h = march.commit(h, z)
    b.w.restore(old)


def verify(b, z, i, clock, kind):
    c, w, h = b.c, b.w, b.h
    row = accepted(z, i, c)
    for k, v in clock.sample(i, c, w).items():
        check(z[k] - v)
    if kind != "replay":
        with patch.object(chain, "clock", clock):
            chain.verify(w, h, b.port, z, i)
    else:
        d = np.c_[z["x"] - w.x, log(z["r"] @ w.r.transpose(0, 2, 1))]
        check(d - z["delta"])
        check((1.5 * d - 0.5 * w.delta) / c.dt - z["vel"])
        check(z["prev"] - w.vel)
        check((1.5 * z["vel"] - 2 * w.vel + 0.5 * w.prev) / c.dt - z["acc"])
        check(z["surface"] - b.port.surface(z["x"]))
        s = lattice(z["surface"], h.surface, c)
        for k in ("edge", "points", "corners"):
            check(getattr(s, k) - z[k])
        check(z["r"][w.roots[0]] - ry(z["beta"]))
        check(z["r"][w.roots[1]] - ry(z["angle"]))
    return row


def run(path, kind, beats, cores, read_only=False):
    assert kind in ("hold", "change", "replay", "test")
    os.sched_setaffinity(0, cores)
    os.environ["WAKE_THREADS"] = str(len(cores))
    install()
    job = json.loads(Path(path).read_text())
    cfg = json.loads(Path(job["config"]).read_text())
    for line in Path(job["manifest"]).read_text().splitlines():
        expected, name = line.split("  ", 1)
        if march.digest(name) != expected:
            raise ValueError(f"changed input {name}")
    b = base(cfg, job)
    assert b.c.period == job["period"]
    c = b.c
    count = job["duration"] * c.period
    common = b.start + count
    b.reference = lambda i: (
        b.ref(i) if i <= common else chain.root / "hold" / f"{i}.npz"
    )
    clock = Schedule(
        b.start,
        count,
        job["margin"],
        job["amplitude"] if kind in ("change", "replay") else 0.0,
    )
    if kind == "test":
        return regression(b, clock)
    out = chain.root / kind
    first = b.start + 1
    if kind == "hold":
        for i in range(first, common + 1):
            z = load(b.ref(i))
            chain.verify(b.w, b.h, b.port, z, i)
            b.h = march.restore(b.w, b.h, z)
        first = common + 1
    assert 2 <= beats <= 4
    end = common + beats * c.period
    if not read_only:
        chain.settings(
            job,
            out,
            kind,
            [
                path,
                __file__,
                job["config"],
                chain.root / "tiled.so",
                b.ref(b.start).parent / "run.json",
                b.ref(b.start),
                b.ref(common),
                job["manifest"],
            ],
        )
    saved = json.loads((out / "run.json").read_text())
    assert saved["case"] == kind and saved["config"] == job
    assert all(march.digest(name) == sha for name, sha in saved["hashes"].items())
    chain.prefix(out, first, end)
    motion = PathMotion(b, count) if kind == "replay" and not read_only else None
    rows = []
    if read_only:
        initial = b.h.grid.copy()
        lines = []
    for i in range(first, end + 1):
        file = out / f"{i}.npz"
        if file.exists():
            z = load(file)
            row = verify(b, z, i, clock, kind)
            if kind == "replay" and (i <= b.start + job["margin"] or i >= common):
                ref = load(b.reference(i))
                for key in ("x", "r", "vel", "acc", "edge", "points"):
                    row[key] = peak(z[key] - ref[key])
                    check(row[key], 1e-8)
                if i <= b.start + job["margin"]:
                    for key in ("F", "gamma", "power"):
                        row[key] = peak(z[key] - ref[key])
                        check(row[key], 1e-9)
            rows.append(row)
            b.h = march.restore(b.w, b.h, z)
            if read_only:
                lines.append(z["edge"])
            if read_only and i % c.period == 0:
                expected = np.concatenate([np.stack(lines[::-1], axis=1), initial], 1)
                age = np.minimum(np.arange(expected.shape[1]), len(lines))
                expected += age[None, :, None, None] * c.dt * c.flow
                row["gridError"] = peak(b.h.grid - expected)
                check(row["gridError"])
                check(b.h.grid[0] * [1, -1, 1] - b.h.grid[1, :, ::-1])
            continue
        if read_only:
            raise FileNotFoundError(file)
        u = clock.sample(i, c, b.w)
        if motion is not None:
            if i > common:
                deadline = time.monotonic() + 900
                while not b.reference(i).exists():
                    if time.monotonic() > deadline or list(
                        (chain.root / "hold").glob("rejected*")
                    ):
                        raise RuntimeError("reference unavailable")
                    time.sleep(1)
            z = prescribed(b, i, u, motion)
        else:
            with patch.object(march, "clock", clock):
                z = march.attempt(
                    b.w,
                    b.h,
                    b.port,
                    b.body,
                    i,
                    True,
                    1e-7,
                    i == first or i % c.period in (0, c.period // 4, 3 * c.period // 4),
                    None,
                )
        z.update(u)
        try:
            accepted(z, i, c)
        except Exception:
            chain.save(out / f"rejected{i}.npz", z)
            raise
        b.h = march.commit(b.h, z)
        chain.save(file, z)
        if i == first or i % 40 == 0 or i == end:
            print(kind, i, z["stamp"], z["wall"], z["normalRel"], flush=True)
    if read_only:
        import pandas as pd

        pd.DataFrame(rows).to_csv(chain.root / (kind + "-restore.csv"), index=False)


if __name__ == "__main__":
    path, kind, beats, cpus, *options = sys.argv[1:]
    run(path, kind, int(beats), list(map(int, cpus.split(","))), options == ["check"])
