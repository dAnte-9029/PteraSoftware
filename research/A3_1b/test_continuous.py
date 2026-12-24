"""Synthetic drift across repeated phases, reversed span and independent starts."""

import numpy as np
from continuous import window


def test_window():
    i = np.arange(11)
    a = i[:, None, None] ** 2 + np.arange(9).reshape(1, 3, 3)
    z = dict(
        step=i + 20,
        t=i / 4,
        q=i * np.pi / 2,
        beta=np.sin(i * np.pi / 2),
        valid=i >= 2,
        flags=np.zeros((11, 3), bool),
        context=i < 2,
        x=a,
        v=a + 1,
    )
    for key, u in [("P", a), ("V", a + 1)]:
        z[key + "0"] = u
        z[key + "1"] = u[:, ::-1] * [1, -1, 1]
    f = window(z, 22, 30)
    s = window(z, 26, 30)
    for key in ("P0", "P1", "V0", "V1", "q"):
        np.testing.assert_array_equal(f[key][4:], s[key])
        np.testing.assert_array_equal(f[key], z[key][2:])
    for k in (0, 1, 3, 4, 5, 7, 8):
        assert f["P0"][k, 0, 0] == (k + 2) ** 2
        np.testing.assert_array_equal(f["V1"][k, -1], (a[k + 2, 0] + 1) * [1, -1, 1])
    for bad in (
        dict(step=z["step"][::-1]),
        dict(valid=i > 2),
        dict(step=z["step"] + 1 * (i == 7)),
    ):
        try:
            window({**z, **bad}, 22, 30)
        except ValueError:
            continue
        raise AssertionError("accepted invalid sequence")


if __name__ == "__main__":
    test_window()
    print("nonperiodic windows passed")


def test_statistics():
    from compare import stats, intervals, rms

    u = np.linspace(0, 2 * np.pi, 41)
    v = 2 * np.cos(u) + 3 * np.sin(3 * u)
    s = stats(v, 1 / 40)
    np.testing.assert_allclose(
        [s["real1"], s["imag3"], s["rest"], s["integral"], s["up"] + s["down"]],
        [1, -1.5, 0, 0, 0],
        atol=1e-12,
    )
    a, b = intervals([-1.0, 3.0], 1.0)
    assert a["end"] == b["start"] == 0.25 and a["work"] == -0.125 and b["work"] == 1.125


def test_partition():
    from regions import zones, S

    g = np.arange(20).reshape(4, 5)
    z = dict(
        order=np.stack([g.ravel(), g[:, ::-1].ravel()]),
        faces=np.stack(
            [v.ravel() for v in (g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1])], 1
        ),
    )
    a, b, rows = zones(S(ns=4, nc=3, vertices=[15]), z)
    assert [r["release"] for r in rows if r["release"] >= 0] == [0, 3]
    np.testing.assert_array_equal(a.reshape(2, 3, 4)[0], a.reshape(2, 3, 4)[1, :, ::-1])
    assert np.bincount(a).tolist() == [2, 6, 16]


if __name__ == "__main__":
    test_statistics()
    test_partition()
    print("harmonics, signed work and mirrored zones passed")
