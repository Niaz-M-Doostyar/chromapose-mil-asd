"""Exact combinatorial checks and two synthetic examples for the supplement."""

import numpy as np
from pathlib import Path
from itertools import permutations
import json
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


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
    # list of independent permutations within consecutive windows checked for a 4,4,2 split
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
