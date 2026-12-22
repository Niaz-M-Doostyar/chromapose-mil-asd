"""Derived comparisons in units of test actors or source scenes."""

from pathlib import Path
import pandas as pd, numpy as np
from experiment import data, folds, fit, change, C, T
from threadpoolctl import threadpool_limits


def single(task):
    groups = pd.read_csv(T / (task + "_groups.csv"))
    outputs = []
    for (c, enc), g in groups.groupby(["C", "encoder"]):
        z = g.pivot(index="group", columns="method", values="accuracy")
        f = "Sampled" if enc == "video" else "Fixed"
        d = z.Ordered - z[f]
        frame = pd.DataFrame(
            {
                "fixed_loss": d,
                "refit_loss": z.Ordered - z.Refit,
                "regained": z.Refit - z[f],
                "headroom": 1 - z.Refit,
                "excess": d + z.Refit - 1,
                "actual_random_loss": z.Ordered - z.Sampled if "Sampled" in z else np.nan,
                "scaled_minus_fixed": z.Scaled - z[f],
            }
        )
        if "Fixed x8" in z:
            frame["excess_eight"] = z.Ordered - z["Fixed x8"] + z.Refit - 1
        rng = np.random.default_rng(4957)
        draw = rng.integers(0, len(z), (20000, len(z)))
        for key, vals in frame.items():
            if vals.isna().any():
                continue
            v = vals.to_numpy()
            lo, hi = np.percentile(v[draw].mean(1), [2.5, 97.5])
            outputs.append(
                [task, c, enc, key, v.mean(), lo, hi, len(v), (v > 1e-9).sum(), (v < -1.0e-9).sum()]
            )
    df = pd.DataFrame(
        outputs,
        columns="dataset C encoder comparison estimate lower upper groups positive negative".split(),
    )
    return df


def check_trajectory(task):
    m, X = data(task)
    y = np.unique(m.action, return_inverse=True)[1].reshape(-1)
    rows = []
    for enc in ["mobile", "resnet"]:
        d, g = change(X[enc])
        for tr, te in folds(task, m):
            f, w, b, s = fit(d[tr], y[tr], 0.01)
            slope = g[te] @ w.T
            pred = (slope + b).argmax(1)
            own = slope[np.arange(len(te)), pred, None]
            delta = slope - own
            intercept = b[pred, None] - b[None]
            crossings = np.full_like(delta, np.inf)
            np.divide(intercept, delta, out=crossings, where=delta > 0)
            first = crossings.min(1)
            assert np.all(first >= 1 - 1.0e-7)
            for r in [2, 4, 8]:
                changed = f(r * g[te]).argmax(1) != pred
                assert np.array_equal(changed, first < r)
            for i, v in enumerate(first):
                rows.append([enc, v])
    rows = pd.DataFrame(rows, columns=["encoder", "first"])
    result = []
    for enc, sub in rows.groupby("encoder"):
        a = sub["first"].to_numpy()
        for r in [1, 2, 4, 8]:
            result.append([task, enc, r, int((a < r).sum()), len(a), int(np.isfinite(a).sum())])
    return pd.DataFrame(
        result, columns="dataset encoder copies switched total finite_crossing".split()
    )


def integrity():
    rows = []
    for task in ["Weizmann", "KTH", "DAVIS"]:
        m, _ = data(task)
        if task == "DAVIS":
            m = m.iloc[: len(m) // 2]
        for (s, k), grp in m.groupby(["scene", "split"]):
            rows.append([task, s, k, len(grp), grp.actor.nunique(), int(grp.n.astype(int).sum())])
    return pd.DataFrame(rows, columns="dataset setting split files units frames".split())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        pd.concat(
            [single(t) for t in ["Weizmann", "KTH", "DAVIS", "To-Weizmann", "To-KTH"]]
        ).to_csv(T / "comparisons.csv", index=False)
        pd.concat([check_trajectory(t) for t in ["Weizmann", "KTH"]]).to_csv(
            T / "switches.csv", index=False
        )
        integrity().to_csv(T / "inventory.csv", index=False)
