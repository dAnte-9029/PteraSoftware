import numpy as np
from geometry import check, contact


def test():
    box = contact.Body(np.empty((0, 3, 3)))
    p = np.array([[[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]])
    faces = np.array([[0, 1, 2, 3]])

    def validate(x):
        return check(x, faces, p[0], 1, [box, box], x[0])

    assert not validate(p)["bad"][0]
    assert not validate(p * [1, -1, -1])["bad"][0]
    a = p.copy()
    a[0, 2] = [0.2, 0.2, 0]
    assert validate(a)["bad"][0]
    q = np.concatenate([p[0, :3], [[0.6, 0.1, -1], [0.6, 0.1, 1], [0.6, 0.4, 1]]])
    f = np.arange(6).reshape(2, 3)
    for z in (q, np.vstack([q[:3], q[:3] + [0.1, 0, 0]])):
        assert (box.scan(z[None], f, True) == 2).all()
    assert not box.scan(p, np.array([[0, 1, 2], [2, 3, 0]]), True).any()
    assert contact.Body(q[None, 3:]).scan(q[None], f[:1], False)[0, 0]
    j = contact.nearest(
        np.zeros((1, 1, 3)),
        np.array([[[0.0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 1, 0]]]),
        np.array([[0, -1], [-1, -1]]),
    )
    assert j[0, 0] == 1.0


if __name__ == "__main__":
    test()


def test_affine():
    from transfer import extend_corner

    X = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    A = extend_corner(np.eye(4), X, np.eye(4)[:3])
    np.testing.assert_allclose(A[-1], [1, -1, 1, 0])


if __name__ == "__main__":
    test_affine()
