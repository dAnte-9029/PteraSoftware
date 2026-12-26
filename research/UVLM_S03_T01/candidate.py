"""Offline whole-vehicle ledger for a T07 Window with locked controls."""

from dataclasses import dataclass

import numpy as np
from numpy import cross
from panels import forces

import assembly as a


@dataclass
class Configuration:
    # Link poses and centroidal tensors are in common body components.
    mass: np.ndarray
    centers: np.ndarray
    tensors: np.ndarray
    stations: np.ndarray
    drag_area: np.ndarray
    probes: np.ndarray
    span: np.ndarray
    chord: np.ndarray
    area: np.ndarray
    slope: np.ndarray
    cd0: np.ndarray
    induced_drag: np.ndarray
    limit: np.ndarray


def evaluate(model, cfg, u, result, panel_points, panel_forces):
    """Evaluate an accepted state or trial. Panel arrays are inertial (N,3)."""
    v = u.velocity @ u.R
    w = u.omega
    acc = u.acceleration @ u.R
    wind = u.wind @ u.R
    g = u.gravity @ u.R
    motion = v, w, acc, u.alpha
    m, c, _, inertia = a.combine(cfg.mass, cfg.centers, cfg.tensors)
    body, _, _ = a.rigid(m, c, inertia, *motion)
    weight = a.join(m * g, cross(c, m * g))
    drag, dissipation, _ = a.drag(
        cfg.stations, c, cfg.drag_area, u.density, v + cross(w, c) - wind, w
    )
    x = model.probes[cfg.probes]
    velocity = wind - v - cross(w, x) + result["induced"][cfg.probes]
    tail, angle, pressure = forces(
        velocity,
        x,
        cfg.span,
        cfg.chord,
        cfg.area,
        u.density,
        cfg.slope,
        cfg.cd0,
        cfg.induced_drag,
        cfg.limit,
    )
    external = weight + drag + tail.sum(0)
    wings = result["wing"]
    roots = wings["roots"].sum((0, 1))
    # Rebuild individual links and both moving node clouds.
    zeros = np.zeros((len(cfg.mass), 6))
    kin = a.absolute(cfg.centers, zeros, zeros, *motion)
    full, momentum, kinetic = a.cloud(cfg.mass, cfg.tensors, cfg.centers, *kin)
    gravity = a.total(cfg.centers, cfg.mass[:, None] * g)
    first = m * c
    mass = m
    for j, T in enumerate(model.port.T):
        r = wings["x"][j] @ T + model.port.origin[j]
        rel = a.components(wings["vel"][j], T)
        dv = a.components(wings["acc"][j], T)
        kin = a.absolute(r, rel, dv, *motion)
        node = model.wing.m
        J = model.wing.j[:, None, None] * np.eye(3)
        d, p, k = a.cloud(node, J, r, *kin)
        full += d
        momentum += p
        kinetic += k
        gravity += a.total(r, node[:, None] * g)
        mass += node.sum()
        first += node @ r
    wing = a.total((panel_points - u.origin) @ u.R, panel_forces @ u.R)
    need = full - gravity - drag - wing
    support = body - external - roots
    independent = need - tail.sum(0)
    power = a.work(support + drag + tail.sum(0), v, w)
    power += momentum[:3] @ g + wings["drivePower"].sum() + wings["airPower"].sum()
    return dict(
        support=support,
        independent=independent,
        needed=need,
        tail=tail,
        angle=angle,
        pressure=pressure,
        drag=drag,
        relative_power=dissipation,
        wing=wing,
        gravity=gravity,
        demand=full,
        center=first / mass,
        momentum=momentum,
        kinetic=kinetic,
        power=power,
        derivative=a.rate(gravity + wing + drag + tail.sum(0) + support, v, momentum),
    )


def advance(window, cfg, u, locked, panels_at_trial, accept):
    """The callback supplies current panel points and forces before commit."""
    diagnostic = {}

    def inspect(result):
        points, forces = panels_at_trial()
        diagnostic.update(evaluate(window.model, cfg, u, result, points, forces))
        diagnostic["accepted"] = bool(accept(diagnostic))
        return diagnostic["accepted"]

    result = window.advance(u, locked, inspect)
    return result, diagnostic
