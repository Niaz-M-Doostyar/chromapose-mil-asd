"""An exact reversal on two four-position signals. Runs offline without Torch."""

from itertools import permutations
import numpy as np
from scaling import means, interval


def main():
    # The class is determined by the slope, using the same threshold for both orders.
    x = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 3.0, 6.0, 9.0]])[:, :, None]
    y = np.array([0, 1])
    d, g = means(x)
    res = []
    for r in (1, 8):
        a = 3 / (4 * r - 1)
        dr, gr = means(np.repeat(x, r, axis=1))
        np.testing.assert_allclose(dr, a * d)
        np.testing.assert_allclose(gr, r * a * g)
        for p in permutations(range(4)):
            block = means(np.repeat(x[:, p], r, axis=1))[0]
            np.testing.assert_allclose(block / a, means(x[:, p])[0])
        for name, scale in [("updated", a), ("frozen", 1.0)]:

            def accuracy(z):
                return ((z[:, 0] / scale > 2) == y).mean()

            diff = accuracy(dr) - accuracy(gr)
            res.append(diff)
            print(name, r, accuracy(dr), accuracy(gr), diff)
    assert res == [0.0, 0.0, 0.5, -0.5]
    rng = np.random.default_rng(74)
    for _ in range(100):
        b, v = rng.normal(size=(2, 6))
        j, lo, hi = interval(b, v)
        for f in [0.01, 0.5, 1.0, 2.0, 80.0]:
            assert ((b + f * v).argmax() == j) == (lo < f < hi)
    print("PASS", res)


if __name__ == "__main__":
    main()
