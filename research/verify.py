"""Read-only checks of published outputs. No simulation required."""
from analyze import R, read, x, np, waves, refs, errors, csv, angle


def records(name):
    return list(csv.DictReader((R / (name + ".csv")).open()))


assert len(waves) == 44 and len(records("errors")) == 88
np.testing.assert_allclose(waves["official"], waves["P6x6t89b2ja0"], atol=1e-11, rtol=0)
assert abs(angle([0, 2 * np.pi])[0] - angle([0, 2 * np.pi])[1]) < 1e-12
for key, L in waves.items():
    assert np.isfinite(L).all()
    for target, ref in refs.items():
        row = next(
            r
            for r in records("errors")
            if r["case"] == key and r["reference"] == target
        )
        np.testing.assert_allclose(
            [float(row[k]) for k in errors(L, ref)],
            list(errors(L, ref).values()),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            float(row["rmse"]) ** 2,
            float(row["bias"]) ** 2 + float(row["ac_rmse"]) ** 2,
            atol=1e-14,
        )
for row in records("metrics"):
    L = {**refs, **waves}[row["case"]]
    assert np.isclose(float(row["mean"]), L.mean(), atol=1e-13)
    for j in (1, 2, 3):
        z = np.sum(2 * L * np.exp(-2j * np.pi * x * j)) / len(x)
        zh = float(row[f"A{j}"]) * np.exp(1j * np.deg2rad(float(row[f"phi{j}"])))
        np.testing.assert_allclose(z, zh, atol=1e-13)
for f in ["timingP", "timingF", "stencil"]:
    for row in records(f):
        a = read(R / (row["case"] + ".csv"))
        assert a.shape == (9, int(row["intervals"]) + 1) and np.isfinite(a).all()
        assert np.max(abs(a[7:] - np.rad2deg(angle(a[0] * 2 * np.pi)))) < 1e-10
for row in records("strip"):
    np.testing.assert_allclose(float(row["J_native"]), 3 * float(row["J_scalar"]))
assert len(records("cache_compare")) == 97
assert (
    max(
        float(r["independent_max_dFM"])
        for r in records("cache_compare")
        if r["independent_max_dFM"]
    )
    < 1e-7
)
assert len(records("probes")) == 60 and len(records("drift")) == 21
assert (
    max(float(r["maximum"]) for r in records("tolerance")[:4])
    <= 1
    < float(records("tolerance")[-1]["maximum"])
)
for name in [
    "lift.png",
    "ports.png",
    "convergence.png",
    "cost.png",
    "harmonics.png",
    "flight.html",
    "draw.webp",
    "lift_validation.pdf",
]:
    assert (R / name).stat().st_size > 10000
print("A0 verification passed")
