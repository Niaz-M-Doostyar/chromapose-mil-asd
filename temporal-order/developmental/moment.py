"""Frame-order invariants, contrasts and multi-scale component summaries."""

from pathlib import Path
import numpy as np, pandas as pd, sys, hashlib
from threadpoolctl import threadpool_limits

d = Path("private")


def mean_pair(a):
    n = len(a)
    return 2 * ((2 * np.arange(n) + 1 - n) @ np.sort(a, axis=0)) / (n * (n - 1))


def desc(a, block_size=16):
    a = np.asarray(a, dtype="float64")
    assert a.ndim == 2 and len(a) > 1 and np.isfinite(a).all()
    g = mean_pair(a)
    f = np.abs(a[1:] - a[:-1]).mean(0)
    # exact mean under independent permutations inside consecutive blocks of 16
    # and at their boundaries, including a possible singleton tail.
    blocks = [a[i : i + block_size] for i in range(0, len(a), block_size)]
    W = np.zeros_like(f)
    prev = None
    for block in blocks:
        if len(block) > 1:
            W += (len(block) - 1) * mean_pair(block)
        if prev is not None:
            W += np.abs(prev[None, :, :] - block[:, None, :]).mean((0, 1))
        prev = block
    W /= len(a) - 1
    return np.stack([a.mean(0), a.std(0), f, g, W])


def geom(g):
    # Region dynamics at multiple time scales
    a = g.astype(float)
    scene = a[
        :,
        [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
            54,
            55,
            56,
            57,
            58,
            59,
            60,
            61,
        ],
    ]
    flag = np.stack(
        [
            a[:, 0] == 0,
            a[:, 0] == 1,
            a[:, 0] > 1,
            a[:, 0] > 2,
            a[:, 59] > 0.5,
            a[:, 7] > 50,
            a[:, 37] > 0,
        ],
        axis=1,
    )
    z = np.column_stack([scene, flag])
    d1 = mean_pair(z)
    lag = np.stack([np.abs(z[k:] - z[:-k]).mean(0) for k in (1, 2, 4, 8, 16, 32, 64, 128, 256)])
    norm = np.divide(lag, d1, out=np.zeros_like(lag), where=d1 > 1e-8)

    def pr(x):
        return np.r_[
            x.mean(0), x.std(0), np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0).ravel()
        ]

    blocks = np.array([part.mean(0) for part in np.array_split(z, 60)])
    return np.r_[pr(z), pr(blocks), d1], lag.ravel(), norm.ravel()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    m = pd.read_csv(root / "results/nested_features/predictions.csv").sort_values("child_id")
    v = np.load(d / "encoders.npz")
    assert np.array_equal(m.child_id, v["ids"])
    seq = {k: [] for k in ["VGG", "MobileNet", "ResNet", "Geometry"]}
    mult = []
    with threadpool_limits(limits=1):
        for i, c in enumerate(m.child_id):
            g = np.load(d / f"{c}.npy")
            a = np.load(root / f"data_cache/feat_vgg16/{c}.npy")
            for k, x in zip(seq, [a, v["X"][i, :, 512:], v["X"][i, :, :512], g]):
                seq[k].append(desc(x))
            mult.append(geom(g))
            if i % 20 == 19:
                print(i + 1, flush=True)
        np.savez(
            d / "order.npz",
            ids=v["ids"],
            **{k: np.stack(val) for k, val in seq.items()},
            **{k: np.stack(val) for k, val in zip(["level", "rate", "rho"], zip(*mult))},
        )
        ds = root / "datasets/ASD_FEAT_2026-10-15"
        df = pd.read_csv(ds / "rgb12m_manifest.csv")
        meta = pd.read_csv(ds / "metadata/labels/subject_labels.csv")
        assert len(df) == 472 and df.child_id.nunique() == 252
        vals = []
        labels = []
        ids = []
        for c, g in df.groupby("child_id"):
            assert g.label.nunique() == 1
            label = int(g.label.iloc[0])
            y = meta.loc[(meta.sub_id == c) & (meta.visit == 12), "asd_36"]
            assert len(y) == 1 and y.item() == ["Not ASD", "ASD"][label]
            blocks = []
            for r in g.itertuples():
                path = root / r.local_path
                assert hashlib.sha256(path.read_bytes()).hexdigest() == r.source_file_sha256
                blocks.append(desc(np.load(path)))
            vals.append(np.mean(blocks, 0))
            labels.append(label)
            ids.append(c)
        assert sum(labels) == 36
        np.savez(d / "infant.npz", ids=ids, labels=labels, I3D=np.stack(vals))
