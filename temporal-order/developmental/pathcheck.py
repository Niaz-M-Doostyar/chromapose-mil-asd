"""Finite permutation moments, independent 512-draw check and decision bounds."""

from order import *
from scipy.spatial.distance import pdist, squareform
import concurrent.futures


def one(t):
    k, i, c, coef, offset, mu, paths = t
    rng = np.random.default_rng(9071 + i)
    var = 0.0
    v = offset
    draws = np.zeros(512) + offset
    for path in paths:
        if k == "Geometry":
            x = np.load(path)
        elif k in ("ResNet", "MobileNet"):
            x = path
        else:
            x = np.load(path)
        x = x.astype(float)
        n = len(x)
        w = coef / len(paths)
        pos = w > 0
        neg = w < 0
        H = squareform(
            pdist(np.ascontiguousarray(x[:, pos] * w[pos]), "cityblock")
            - pdist(np.ascontiguousarray(x[:, neg] * (-w[neg])), "cityblock")
        )
        avg, vr = mean_var(H)
        v += avg
        var += vr
        q = np.stack([rng.permutation(n) for _ in range(len(draws))])
        draws += H[q[:, :-1], q[:, 1:]].mean(1)
    assert abs(v - mu) < 1.0e-7
    bound = var / (var + mu**2) if mu or var else 0
    return [
        mu,
        var,
        bound,
        draws.mean(),
        draws.var(),
        np.mean(draws >= 0),
        np.mean((draws >= 0) != (mu >= 0)),
    ]


def inputs(root):
    m = pd.read_csv(root / "results/nested_features/predictions.csv").sort_values("child_id")
    ids = m.child_id.to_numpy()
    cfg = np.load(d / "encoders.npz")
    assert np.array_equal(ids, cfg["ids"])
    v = cfg["X"]
    ds = root / "datasets/ASD_FEAT_2026-10-15"
    df = pd.read_csv(ds / "rgb12m_manifest.csv")
    for k in ["MobileNet", "ResNet", "Geometry", "VGG", "I3D"]:
        a = np.load(d / (k + "_weights.npz"))
        b = np.load(d / (k + "_scores.npz"))
        items = []
        for i, c in enumerate(np.load(d / "infant.npz")["ids"] if k == "I3D" else ids):
            if k == "MobileNet":
                p = [v[i, :, 512:]]
            elif k == "ResNet":
                p = [v[i, :, :512]]
            elif k == "Geometry":
                p = [d / (c + ".npy")]
            elif k == "VGG":
                p = [root / f"data_cache/feat_vgg16/{c}.npy"]
            else:
                p = [root / f for f in df.loc[df.child_id == c, "local_path"]]
            items.append((k, i, c, a["co"][i], a["intercept"][i], b["Global fixed"][i], p))
        yield k, b, items


if __name__ == "__main__":
    t = time.time()
    summaries = []
    with threadpool_limits(limits=1), concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for k, b, items in inputs(Path(sys.argv[1])):
            stats = []
            for n, z in enumerate(pool.map(one, items)):
                stats.append(z)
                if n % 40 == 39:
                    print(k, n, round(time.time() - t), flush=True)
            stats = np.array(stats)
            np.save(d / (k + "_checks.npy"), stats)
            mu, var, bound, mc, mcv, p, dis = stats.T
            y = b["y"]
            pred = mu >= 0
            old = b["Observed"] >= 0
            acc = np.where(y, p, 1 - p)
            ba = lambda a: (a[y == 1].mean() + a[y == 0].mean()) / 2
            correct = pred == y
            summaries.append(
                [
                    k,
                    len(y),
                    ba(correct),
                    ba(acc),
                    ba(correct * (1 - bound)),
                    ba(correct + (~correct) * bound),
                    np.mean(dis),
                    np.mean(bound),
                    np.mean(bound <= 0.05),
                    np.mean(np.where(old, 1 - p, p)),
                    np.abs(mc - mu).max(),
                    np.sqrt(np.mean((mc - mu) ** 2 / var)),
                    np.median(mcv / var),
                ]
            )
            pd.DataFrame(
                summaries,
                columns=[
                    "feature",
                    "children",
                    "projected_BA",
                    "MC_BA",
                    "lower_BA",
                    "upper_BA",
                    "MC_sign_disagreement",
                    "disagreement_bound",
                    "certified_fraction_at_5pct",
                    "MC_flip_from_ordered",
                    "max_abs_MC_error",
                    "normalised_RMSE",
                    "median_variance_ratio",
                ],
            ).to_csv("permutation_validation.csv", index=False)
            print(summaries[-1], flush=True)
