"""Post hoc reciprocal train/test comparison and material replication test."""

import numpy as np, pandas as pd
from experiment import data, folds, fit, change, T, threadpool_limits


def run(task):
    m, X = data(task)
    y = np.unique(m.action, return_inverse=True)[1].reshape(-1)
    rows = []
    for name, x in X.items():
        if name == "video":
            a = x[:, 0]
            g = x[:, 2]
            test = x[:, 3:7]
        else:
            a, g = change(x)
            test = g[:, None, :]
        for tr, te in folds(task, m):
            f, _, _, _ = fit(a[tr], y[tr], 0.01)
            q, _, _, _ = fit(g[tr], y[tr], 0.01)
            arr = np.column_stack(
                [
                    f(a[te]).argmax(-1) == y[te],
                    (f(test[te]).argmax(-1) == y[te, None]).mean(1),
                    q(a[te]).argmax(-1) == y[te],
                    (q(test[te]).argmax(-1) == y[te, None]).mean(1),
                ]
            )
            # Independently recheck all 16-to-128-frame repetitions with real replicated arrays.
            if name != "video" and task != "DAVIS":
                for r in [2, 4, 8]:
                    D = []
                    G = []
                    n = 16 * r
                    for z in np.array_split(x, max(1, len(x) // 30)):
                        xx = np.repeat(z, r, axis=1)
                        D.append(np.abs(np.diff(xx, axis=1)).mean(1))
                        G.append(
                            np.einsum(
                                "n,pnf->pf",
                                2 * (2 * np.arange(n) + 1 - n) / (n * (n - 1)),
                                np.sort(xx, axis=1),
                            )
                        )
                    d = np.concatenate(D)
                    ag = np.concatenate(G)
                    np.testing.assert_allclose(d, 15 / (n - 1) * a, atol=1.0e-10)
                    np.testing.assert_allclose(ag, 15 * r / (n - 1) * g, atol=1.0e-10)
                    h = fit(d[tr], y[tr], 0.01)[0]
                    assert np.array_equal(h(ag[te]).argmax(1), f(r * g[te]).argmax(1))
            for k, v in zip(te, arr):
                rows.append([name, m.actor[k], *v])
    cols = ["OO", "OU", "UO", "UU"]
    s = (
        pd.DataFrame(rows, columns=["encoder", "unit"] + cols)
        .groupby(["encoder", "unit"])[cols]
        .mean()
    )
    s["match_advantage"] = (s.OO + s.UU - s.OU - s.UO) / 2
    old = pd.read_csv(T / (task + "_groups.csv"))
    agg = []
    for enc, z in s.groupby(level=0):
        orig = old[(old.C == 0.01) & (old.encoder == enc)].pivot(
            index="group", columns="method", values="accuracy"
        )
        np.testing.assert_allclose(
            z[["OO", "OU", "UU"]].values,
            orig[["Ordered", ("Sampled" if enc == "video" else "Fixed"), "Refit"]].values,
            atol=1.0e-10,
        )
        v = z.match_advantage.to_numpy()
        lo, hi = np.percentile(
            np.random.default_rng(4957).choice(v, (20000, len(z))).mean(1), [2.5, 97.5]
        )
        agg.append([task, enc, len(z), *z.mean().tolist(), lo, hi])
    return pd.DataFrame(
        agg, columns=["dataset", "encoder", "units"] + cols + ["match_advantage", "lower", "upper"]
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        t = pd.concat([run(task) for task in ["Weizmann", "KTH", "DAVIS"]])
        t.to_csv(T / "cross_orders.csv", index=False)
        print(t.to_string(index=False))
