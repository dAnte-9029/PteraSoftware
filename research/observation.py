"""Pressure observation operator audit, using the explicitly recorded point estimates."""
from analyze import R, x, np, read, errors, save, refs, angle, rows, rms

detail = []
aggregate = []
for c, s in [(6, 12), (6, 18), (9, 18), (12, 18), (15, 18)]:
    t, full, sparse, *ports = read(R / f"synthetic{c}x{s}.csv")
    for name, wave in [("grid", full), ("nine", sparse)]:
        y = np.interp(x, t, wave)
        aggregate.append(
            dict(
                c=c,
                s=s,
                source=name,
                mean=y.mean(),
                rms=rms(y),
                **errors(y, refs["cycle"]),
            )
        )
    for row, p in zip(rows, ports):
        name = row["port"]
        phase, raw = np.loadtxt(
            "validation/experimental_data/"
            + name
            + "_point_experimental_pressures.csv",
            delimiter=",",
        ).T
        exp = 248.84 * np.interp(x, phase, raw)
        sim = np.interp(x, t, p / np.cos(angle(2 * np.pi * t)))
        detail.append(
            dict(
                c=c,
                s=s,
                port=name,
                exp_Pa=exp.mean(),
                sim_Pa=sim.mean(),
                exp_sd=exp.std(),
                sim_sd=sim.std(),
                corr=np.corrcoef(exp, sim)[0, 1],
                rmse_Pa=rms(sim - exp),
            )
        )
save("local_pressure", detail)
save("operator", aggregate)
