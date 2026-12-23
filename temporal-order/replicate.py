"""Second implementation for the external comparison. Refit from cached representations.
Uses explicit arithmetic, no measurement or probe helpers from the main experiment.
"""

from pathlib import Path
import argparse
from itertools import combinations
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from selection import PRIMARY, report
from ipn import metadata


def evaluate(data, out):
    d = metadata(data)
    pd.DataFrame(report(d)).to_csv(out / "cohort.csv", index=False)
    keys = sorted(d.key.unique())
    keep = {k for j, k in enumerate(keys) if (j % 40) < PRIMARY[j // 40] and j != 187}
    q = d[d.key.isin(keep)].copy()
    q["role"] = q.key.str.split("_").str[:2].str.join("_")
    assert q.role.nunique() == q.person.nunique()
    assert q.groupby("role").split.nunique().max() == 1 and q.groupby("number").size().max() == 1
    y = q.class_id.to_numpy() - 6
    assert np.array_equal(y, np.unique(q.action, return_inverse=True)[1])
    t = q.split.to_numpy() == "test"
    people = q.role.to_numpy()[t]
    allrows = []
    for name in ["mobile", "resnet", "token", "video", "swin"]:
        items = []
        for r in q.itertuples():
            with np.load(Path("private/ipn") / f"{r.number:04d}.npz") as f:
                items.append(f[name].astype("float64"))

        def agg(a):
            return np.array([a[people == p].mean() for p in np.unique(people)])

        def fit(x):
            mean = x.mean(axis=0)
            sd = x.std(axis=0)
            sd[sd == 0] = 1.0
            c = LogisticRegression(C=0.01, tol=1e-10, max_iter=3000, class_weight="balanced")
            c.fit((x - mean) / sd, y[~t])
            return lambda z: c.predict((z - mean) / sd)

        if name in ("mobile", "resnet", "token"):
            m = np.array(items)
            u = m.shape[1]
            D = np.mean(abs(m[:, 1:] - m[:, :-1]), 1)
            G = sum(abs(m[:, i] - m[:, j]) for i, j in combinations(range(u), 2)) / (
                u * (u - 1) / 2
            )
            pred = fit(D[~t])
            table = pd.read_csv(out / "scaling.csv")
            for r in [1, 2, 4, 8]:
                row = table.query('dataset=="IPN" and encoder==@name and r==@r').iloc[0]
                a = (u - 1) / (r * u - 1)
                loss = []
                for policy, f in [("updated", 1), ("frozen", a)]:
                    correct = []
                    for s, z in [("o", f * D[t]), ("u", f * r * G[t])]:
                        v = agg(pred(z) == y[t])
                        np.testing.assert_allclose(v.mean(), row[policy + "_" + s], atol=1e-10)
                        correct.append(v)
                    loss.append(correct[0] - correct[1])
                delta = loss[0] - loss[1]
                boot = np.random.default_rng(4957).choice(delta, (20000, len(delta))).mean(axis=1)
                np.testing.assert_allclose(
                    np.quantile(boot, [0.025, 0.975]),
                    [row.delta_loss_lo, row.delta_loss_hi],
                    atol=1e-10,
                )
                allrows.append((name, r, "contrast", delta.mean(), len(y[t]), len(delta)))
        else:
            df = pd.read_csv(out / "input_orders.csv")
            row = df.query('dataset=="IPN" and encoder==@name').iloc[0]
            test = np.stack([x for x, j in zip(items, t) if j])
            for key, order in [("O", 0), ("U", 1)]:
                pred = fit(np.stack([x[order] for x, j in zip(items, t) if not j]))
                for dest, indices in [("O", [0]), ("U", range(1, 5))]:
                    acc = agg(
                        np.stack([pred(test[:, i]) == y[t] for i in indices], axis=1)
                    ).mean()
                    np.testing.assert_allclose(acc, row[key + dest], atol=1e-10)
                    allrows.append((name, 1, key + dest, acc, t.sum(), len(np.unique(people))))
    pd.DataFrame(
        allrows, columns=["encoder", "r", "endpoint", "value", "clips", "people"]
    ).to_csv(out / "second_implementation.csv", index=False)
    print("PASS. 12 policy contrasts and 8 video accuracies recomputed on held-out participants.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ipn", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("tables"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        evaluate(a.ipn, a.out)
