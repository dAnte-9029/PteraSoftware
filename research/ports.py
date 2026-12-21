"""Synthetic sampling of the native pressure method on the rigid wing."""
from run import case, np, R
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from analyze import areas, rms, save, x, angle

xy = np.array(
    [
        [0.012, 0.036],
        [0.036, 0.036],
        [0.06, 0.036],
        [0.01308, 0.107],
        [0.0342, 0.107],
        [0.05532, 0.107],
        [0.01569, 0.1775],
        [0.03069, 0.176],
        [0.04569, 0.162825],
    ]
)
A = np.concatenate(list(areas.values()))


def sample_ports(c, s, n=80, check=False):
    out = []
    solver = case(c, s, n, 2, "P", "pressure", export=True)
    planes = [p.airplanes[0] for p in solver.steady_problems[-n - 1 :]]
    wing = planes[0].wings[0]
    centers = np.array(
        [
            np.mean([p.Frpp_G_Cg, p.Flpp_G_Cg, p.Blpp_G_Cg, p.Brpp_G_Cg], 0)
            for p in wing._panels.flat
        ]
    )
    loc = np.c_[centers[:, 0], np.hypot(centers[:, 1] - 0.0025, centers[:, 2])]
    assert np.min(centers[:, 1]) > 0
    # Pressure is uniform over each native panel. Use its center as the representative site.
    pz = np.array(
        [[p.forces_GP1[2] / p.area for p in a.wings[0]._panels.flat] for a in planes]
    )
    sample = LinearNDInterpolator(loc, pz.T)(xy)
    assert np.isfinite(sample).all()
    exact = np.array([-a.forces_W[2] for a in planes])
    np.testing.assert_allclose(
        exact, 2 * pz @ np.array([p.area for p in wing._panels.flat]), atol=1e-10
    )
    sparse = 2 * A @ sample
    keys = dict(full=exact, ports=sparse)
    if check:
        keys["nearest"] = 2 * A @ NearestNDInterpolator(loc, pz.T)(xy)
        from analyze import errors, refs

        for name, y in keys.items():
            y = np.interp(x, np.arange(n + 1) / n, y)
            out.append(
                dict(
                    intervals=n,
                    method=name,
                    mean=y.mean(),
                    rms=rms(y),
                    **errors(y, refs["cycle"]),
                )
            )
        return out
    for name, y in keys.items():
        y = np.interp(x, np.arange(n + 1) / n, y)
        out.append(
            dict(
                chord=c,
                span=s,
                sample=name,
                area_m2=A.sum()
                if name == "ports"
                else sum(p.area for p in wing._panels.flat),
                mean_N=y.mean(),
                rms_N=rms(y),
            )
        )
    np.savetxt(
        R / f"synthetic{c}x{s}.csv",
        np.c_[np.arange(n + 1) / n, exact, sparse, sample.T],
        delimiter=",",
        header="phase,full_N,ports_N," + ",".join(f"Pz{i}_Pa" for i in range(9)),
        comments="",
    )
    return out


if __name__ == "__main__":
    import sys

    if "check" in sys.argv:
        save(
            "sampling_check",
            [r for n in [80, 160] for r in sample_ports(15, 18, n, True)],
        )
    else:
        save(
            "sampling",
            [
                r
                for c, s in [(6, 12), (6, 18), (9, 18), (12, 18), (15, 18)]
                for r in sample_ports(c, s)
            ],
        )
