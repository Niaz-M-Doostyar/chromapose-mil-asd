"""Audit adjacent differences for affine video classifiers. Never use clinical results as inputs."""

import sys, numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from scipy.special import expit
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from itertools import permutations
from moment import desc

d = Path("private")


def mean_var(H):
    n = len(H)
    assert n >= 2 and H.shape == (n, n) and np.allclose(H, H.T) and np.allclose(H.diagonal(), 0)
    # H is symmetric with zero diagonal. The statistic averages n-1 edge costs.
    rows = H.sum(1)
    A = rows.sum() / 2
    B = np.square(H).sum() / 2
    v = 2 * B / n - 2 * (rows @ rows) / (n * (n - 1)) + 4 * A * A / (n * n * (n - 1))
    assert v >= -1e-8 * max(1, B)
    return 2 * A / (n * (n - 1)), max(0.0, v) / (n - 1) ** 2


def selftest():
    rng = np.random.default_rng(591)
    err = []
    for n in range(2, 9):
        x = rng.normal(size=(n, 4))
        x[1] = x[0]
        w = np.array([1.0, -0.3, 0.2, -0.8])
        H = np.abs(x[:, None] - x[None, :]) @ w
        p = np.array(list(permutations(range(n))))
        a = H[p[:, :-1], p[:, 1:]].mean(1)
        u, v = mean_var(H)
        err.append([n, len(p), abs(u - a.mean()), abs(v - a.var()), abs(u - desc(x)[3] @ w)])
    # list of independent within-block permutations checked for a 4,4,2 split
    import itertools

    x = rng.normal(size=(10, 3))
    w = rng.normal(size=3)
    blocks = np.split(x, [4, 8])
    b = []
    for z in itertools.product(*[permutations(t) for t in blocks]):
        b.append(np.abs(np.diff(np.vstack(z), axis=0)).mean(0) @ w)
    exact = desc(x, block_size=4)[4] @ w
    test = dict(all_permutations=err, blocked=[len(b), float(abs(exact - np.mean(b)))])
    assert np.max(np.array(err)[:, 2:]) < 1e-10 and test["blocked"][1] < 1e-10
    Path("checks.json").write_text(json.dumps(test, indent=2))


def score(y, a):
    tn, fp, fn, tp = confusion_matrix(y, a >= 0, labels=[0, 1]).ravel()
    return [
        float((tn + tp) / len(y)),
        float((tn / (tn + fp) + tp / (tp + fn)) / 2),
        roc_auc_score(y, a),
        int(tn),
        int(fp),
        int(fn),
        int(tp),
    ]


def fits(x, y, folds, c):
    M, S, D, G, W = x.transpose(1, 0, 2)
    controls = {
        "Observed": D,
        "Local refit": W,
        "Global refit": G,
        "Residual": D - G,
        "Relative": np.divide(D, G, out=np.zeros_like(D), where=G > 1e-10),
        "State": M,
        "Mean and SD": np.hstack([M, S]),
        "Mixed ordered": np.hstack([M, S, D]),
        "Mixed refit": np.hstack([M, S, G]),
        "Augmented": np.hstack([G, D - G]),
    }
    out = {}
    co = np.empty_like(D)
    intercept = np.zeros(len(y))
    for k, T in controls.items():
        out[k] = np.full(len(y), np.nan)
        for tr, te in folds:
            assert not np.intersect1d(tr, te).size
            sc = StandardScaler().fit(T[tr])
            model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, tol=1e-7).fit(
                sc.transform(T[tr]), y[tr]
            )
            out[k][te] = model.decision_function(sc.transform(T[te]))
            if k == "Observed":
                co[te] = model.coef_[0] / sc.scale_
                intercept[te] = model.intercept_[0] - co[te[0]] @ sc.mean_
        assert np.isfinite(out[k]).all()
    np.testing.assert_allclose((co * D).sum(1) + intercept, out["Observed"], atol=1e-8)
    for k, t in [("Global fixed", G), ("Local fixed", W)]:
        out[k] = intercept + (co * t).sum(1)
    return out, co, intercept


def study(root):
    t0 = time.time()
    m = pd.read_csv(root / "results/nested_features/predictions.csv").sort_values("child_id")
    a = np.load(d / "order.npz")
    b = np.load(d / "infant.npz")
    assert np.array_equal(a["ids"], m.child_id) and len(np.unique(b["ids"])) == 252
    rows = []
    basis = {}
    for k in ["VGG", "MobileNet", "ResNet", "Geometry", "I3D"]:
        isinf = k == "I3D"
        x = b[k] if isinf else a[k]
        y = b["labels"] if isinf else m.label.to_numpy()
        original = None
        for r in range(10):
            if r == 0 and not isinf:
                folds = [(np.where(m.fold != i)[0], np.where(m.fold == i)[0]) for i in range(5)]
            else:
                folds = list(
                    StratifiedKFold(
                        5, shuffle=True, random_state=2212 if r == 0 else 4000 + r
                    ).split(x, y)
                )
            for c in [0.01, 0.001, 0.1] if r == 0 else [0.01]:
                out, co, intercept = fits(x, y, folds, c)
                if r == 0 and c == 0.01:
                    np.savez(d / (k + "_weights.npz"), co=co, intercept=intercept)
                    original = out
                for name, s in out.items():
                    rows.append(
                        [k, r, c, name, *score(y, s), np.mean((s >= 0) != (out["Observed"] >= 0))]
                    )
        basis[k] = original
        np.savez(d / (k + "_scores.npz"), y=y, **original)
        print(k, "complete", round(time.time() - t0, 1), flush=True)
    table = pd.DataFrame(
        rows,
        columns=[
            "feature",
            "repeat",
            "C",
            "model",
            "accuracy",
            "BA",
            "AUC",
            "TN",
            "FP",
            "FN",
            "TP",
            "disagreement",
        ],
    )
    table.to_csv("order_repeats.csv", index=False)
    print(
        table[(table.repeat == 0) & (table.C == 0.01)]
        .pivot(index="model", columns="feature", values="BA")
        .round(3)
    )
    print(table[(table.C == 0.01)].groupby(["model", "feature"]).BA.mean().unstack().round(3))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        selftest()
        study(Path(sys.argv[1]))
