"""Small, data-free, deterministic test of the estimation and permutation procedures."""

from pathlib import Path
import os, sys, tempfile, json
import numpy as np
from experiment import change, predict_frame, predict_video

sys.path.insert(0, str(Path(__file__).resolve().parent / "developmental"))
import order, stats


def run():
    order.selftest()
    stats.controls()
    expected = {"amplitude": [1.0, 0.5, 1.0, 1.0], "order": [1.0, 0.5, 0.5, 0.5]}
    observed = json.loads(Path("synthetic.json").read_text())
    assert observed == expected
    print(observed)
    rng = np.random.default_rng(47)
    x = rng.normal(size=(36, 16, 8))
    v = rng.normal(size=(36, 7, 8))
    y = np.tile(np.arange(3), 12)
    tr = np.arange(24)
    te = np.arange(24, 36)
    for rec in [predict_frame(x, y, tr, te, 0.01, True, False), predict_video(v, y, tr, te, 0.01)]:
        assert set(["Ordered", "Sampled", "Centred", "Scaled", "Refit", "Reverse"]) <= set(rec)
        assert all(np.isfinite(z).all() for z in rec.values())
    d, g = change(x)
    for i, a in enumerate(x):
        np.testing.assert_allclose(order.desc(a)[2:4], np.stack([d[i], g[i]]), atol=1e-10)
    print("PASS: analytic moments, block permutations, synthetic controls, repetition, probe fits.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as p:
        try:
            os.chdir(p)
            run()
        finally:
            os.chdir(cwd)
