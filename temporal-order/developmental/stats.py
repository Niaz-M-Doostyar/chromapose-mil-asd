"""Balanced paired participant statistics, intercept adjustment and controls."""

from order import *


def rotate_center(X, y, folds, c=0.01):
    D, G = X[:, 2], X[:, 3]
    pred = np.full((len(y), 4), np.nan)
    for tr, te in folds:

        def fit(T):
            sc = StandardScaler().fit(T[tr])
            model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, tol=1e-7).fit(
                sc.transform(T[tr]), y[tr]
            )
            return lambda x: model.decision_function(sc.transform(x))

        h = fit(D)
        pred[te] = np.stack(
            [h(D[te]), h(G[te]), h(G[te]) - (h(G[tr]) - h(D[tr])).mean(), fit(G)(G[te])], 1
        )
    assert np.isfinite(pred).all()
    return pred.T


def calc(y, v):
    a = score(y, v)
    return [*a, np.mean(v >= 0)]


def assess(k, y, s):
    labels = ["Ordered", "Fixed", "Centred", "Refit"]
    z = []
    rng = np.random.default_rng(1525)
    yy = y == 1
    nn = y == 0
    u, v = [
        rng.multinomial(t.sum(), np.ones(t.sum()) / t.sum(), size=10000) / t.sum() for t in (yy, nn)
    ]
    boot = []
    for i, sc in enumerate(s):
        pos = sc[yy]
        neg = sc[nn]
        m = (pos[:, None] > neg).astype(float) + 0.5 * (pos[:, None] == neg)
        boot.append(np.column_stack([0.5 * (u @ (pos >= 0) + v @ (neg < 0)), ((u @ m) * v).sum(1)]))
    boot = np.array(boot)
    for i, j in [(1, 0), (2, 0), (3, 0), (3, 1), (2, 1)]:
        h = (s[i] >= 0) == y
        g = (s[j] >= 0) == y
        intervals = np.percentile(boot[i] - boot[j], [2.5, 97.5], axis=0)
        dif = np.array(calc(y, s[i])[1:3]) - np.array(calc(y, s[j])[1:3])
        z.append(
            [
                k,
                labels[i],
                labels[j],
                int((h & ~g).sum()),
                int((g & ~h).sum()),
                np.mean(g != h),
                *dif,
                *intervals.flatten(),
            ]
        )
    return z


def controls():
    # 100 synthetic subjects per class. Every subject has 48 zeros and 48 positive entries.
    # A: 8 alternating runs for all, nonzero amplitudes 1 or 2.
    # B: 8 runs for class zero and 16 for class one. Identical amplitude and same multiset.
    y = np.repeat([0, 1], 100)
    out = {}
    for st in ["amplitude", "order"]:
        data = []
        for i, k in enumerate(y):
            runs = 8 if st == "amplitude" else 8 * (1 + k)
            amp = 1 + k if st == "amplitude" else 1
            q = np.repeat(np.arange(runs) % 2, 96 // runs).astype(float)
            if i % 2:
                q = q[::-1]
            data.append(desc((amp * q)[:, None]))
        z = rotate_center(
            np.stack(data),
            y,
            list(StratifiedKFold(5, shuffle=True, random_state=33).split(data, y)),
        )
        out[st] = [score(y, s)[1] for s in z]
    Path("synthetic.json").write_text(json.dumps(out))
    assert np.allclose(out["amplitude"], [1, 0.5, 1, 1]) and np.allclose(
        out["order"], [1, 0.5, 0.5, 0.5]
    )


def run(root):
    controls()
    m = pd.read_csv(root / "results/nested_features/predictions.csv").sort_values("child_id")
    a = np.load(d / "order.npz")
    b = np.load(d / "infant.npz")
    reps = []
    effects = []
    compact = []
    local = []

    def partitions(y, r, inf):
        if r == 0 and not inf:
            return [(np.where(m.fold != i)[0], np.where(m.fold == i)[0]) for i in range(5)]
        return list(
            StratifiedKFold(5, shuffle=True, random_state=2212 if r == 0 else 4000 + r).split(
                np.zeros(len(y)), y
            )
        )

    labs = ["Ordered", "Fixed", "Centred", "Refit"]
    for k in ["VGG", "MobileNet", "ResNet", "Geometry", "I3D"]:
        inf = k == "I3D"
        x = b[k] if inf else a[k]
        y = b["labels"] if inf else m.label.to_numpy()
        for r in range(10):
            for c in [0.01, 0.001, 0.1] if r == 0 else [0.01]:
                s = rotate_center(x, y, partitions(y, r, inf), c)
                for label, row in zip(labs, s):
                    reps.append(
                        [
                            k,
                            r,
                            c,
                            label,
                            *calc(y, row),
                            np.mean((row >= 0) != (s[0] >= 0)),
                            np.mean(row - s[0]),
                        ]
                    )
                if r == 0 and c == 0.01:
                    check = np.load(d / (k + "_scores.npz"))
                    for i, key in zip([0, 1, 3], ["Observed", "Global fixed", "Global refit"]):
                        np.testing.assert_allclose(s[i], check[key], atol=1e-7)
                    effects += assess(k, y, s)
                    np.savez(d / (k + "_full.npz"), s=s, y=y)
        print(k, flush=True)
    cols = [
        "feature",
        "repeat",
        "C",
        "method",
        "accuracy",
        "BA",
        "AUC",
        "TN",
        "FP",
        "FN",
        "TP",
        "positive",
        "disagree",
        "mean_shift",
    ]
    pd.DataFrame(reps, columns=cols).to_csv("estimates.csv", index=False)
    pd.DataFrame(
        effects,
        columns=[
            "feature",
            "first",
            "second",
            "gain_count",
            "loss_count",
            "flip",
            "delta_ba",
            "delta_auc",
            "ba_lo",
            "auc_lo",
            "ba_hi",
            "auc_hi",
        ],
    ).to_csv("contrasts.csv", index=False)
    for k in ["VGG", "Geometry"]:
        matrices = []
        for cid in m.child_id:
            path = root / f"data_cache/feat_vgg16/{cid}.npy" if k == "VGG" else d / (cid + ".npy")
            t = np.load(path)
            matrices.append(
                np.stack(
                    [
                        desc(t[np.linspace(0, len(t) - 1, n).round().astype(int)])
                        for n in [96, 192, 384, 768]
                    ]
                )
            )
        y = m.label.to_numpy()
        for n, x in zip([96, 192, 384, 768], np.stack(matrices).transpose(1, 0, 2, 3)):
            for r in range(10):
                out = rotate_center(x, y, partitions(y, r, False))
                for label, z in zip(labs, out):
                    compact.append(
                        [
                            k,
                            n,
                            r,
                            label,
                            *calc(y, z),
                            np.mean((out[0] >= 0) != (z >= 0)),
                            np.mean(z - out[0]),
                        ]
                    )
        print(k, "sparse", flush=True)
    pd.DataFrame(compact, columns=["feature", "length", "repeat", "method", *cols[4:]]).to_csv(
        "density.csv", index=False
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))
