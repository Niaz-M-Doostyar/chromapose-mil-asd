"""Scaling of changes under exact and sampled permutations. Outputs contain aggregate data only."""

import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def train(z, y):
    s = StandardScaler().fit(z)
    h = LogisticRegression(class_weight="balanced", C=0.01, max_iter=3000, tol=1e-10).fit(
        s.transform(z), y
    )
    assert max(h.n_iter_) < 3000 and np.array_equal(h.classes_, np.arange(len(h.classes_)))
    return s, h


def datasets(task, ipn=None):
    if task in ("IPN", "Complete"):
        from ipn import metadata, CACHE
        from selection import subset

        d = subset(metadata(ipn))
        if task == "Complete":
            d = d[d.groupby("person").key.transform("nunique") == 4]
        d = d.reset_index(drop=True)
        meta = d[["key", "split", "person", "action"]].to_numpy()
        ids = d.number.to_numpy()
        files = [CACHE / f"{i:04d}.npz" for i in ids]
        for key in ["source", "frames"]:
            val = []
            for f in files:
                with np.load(f) as instance:
                    val.append(instance[key].item())
            assert len(set(val)) == (len(d) if key == "frames" else d.key.nunique())
            is_test = meta[:, 1] == "test"
            assert not set(np.array(val)[~is_test]) & set(np.array(val)[is_test])

        def get(k):
            vals = []
            for f in files:
                with np.load(f) as inst:
                    vals.append(inst[k])
            return vals

    else:
        src = [
            np.load(Path("private") / (name + ".npz"))
            for name in (["weizmann"] if task == "Weizmann" else ["d1", "d2", "d3", "d4"])
        ]
        meta = np.concatenate([v["meta"] for v in src])
        ids = (
            np.random.default_rng(320601).permutation(692)[
                slice(0, 93) if task == "Weizmann" else slice(93, None)
            ]
            + 1000
        )

        def get(k):
            if k in ["mobile", "resnet", "video"]:
                return np.concatenate([v[k] for v in src])
            out = []
            for i, h in zip(ids, meta[:, 6]):
                with np.load(Path("private/bridge") / f"{i}.npz") as t:
                    assert t["frames"] == h
                    out.append(t[k])
            return out

    group = meta[:, 2]
    y = np.unique(meta[:, 3], return_inverse=True)[1].reshape(-1)
    folds = (
        [group == x for x in np.unique(group)] if task == "Weizmann" else [meta[:, 1] == "test"]
    )
    for test in folds:
        assert not set(group[test]).intersection(group[~test])
    if task in ["IPN", "Complete"]:
        assert (d.split == "test").any() and (d.split == "train").any()
    else:
        assert sum(t.sum() for t in folds) == dict(KTH=216, Weizmann=93)[task]
    return y, group, folds, ids, get


def summarise(g):
    n = len(g)
    bs = np.random.default_rng(4957).integers(n, size=(20000, n))
    out = {}
    for key, v in g.items():
        a = v.to_numpy()
        lower, upper = np.quantile(a[bs].mean(1), [0.025, 0.975])
        out.update({key: a.mean(), key + "_lo": lower, key + "_hi": upper})
    return out


def means(x):
    n = x.shape[1]
    D = np.abs(np.diff(x, axis=1)).mean(1)
    G = np.einsum("t,btf->bf", 2 * (2 * np.arange(n) + 1 - n) / (n * (n - 1)), np.sort(x, axis=1))
    return D, G


def interval(b, m):
    # Region of positive scale factors giving the winning class at scale 1.
    j = (b + m).argmax()
    idx = np.arange(len(b)) != j
    slope = m[j] - m[idx]
    delta = b[idx] - b[j]
    lo = max(0, np.max(delta[slope > 0] / slope[slope > 0], initial=-np.inf))
    hi = np.min(delta[slope < 0] / slope[slope < 0], initial=np.inf)
    return j, lo, hi


def check(ds, enc, x, y, group, folds, ids):
    n = x.shape[1]
    D, G = means(x)
    rows = []
    tests = []
    for test in folds:
        s, h = train(D[~test], y[~test])
        w = h.coef_ / s.scale_
        b = h.intercept_ - w @ s.mean_
        for r in [1, 2, 4, 8]:
            a = (n - 1) / (r * n - 1)
            dr, gr = [
                np.concatenate(t)
                for t in zip(
                    *(
                        means(np.repeat(chunk, r, axis=1))
                        for chunk in np.array_split(x, 1 + len(x) // 48)
                    )
                )
            ]
            np.testing.assert_allclose(dr, a * D, atol=1e-10, rtol=1e-9)
            np.testing.assert_allclose(gr, r * a * G, atol=1e-10, rtol=1e-9)
            sr = StandardScaler().fit(dr[~test])
            actual = {
                key: h.decision_function(norm.transform(data[test]))
                for key, norm, data in [
                    ("updated_o", sr, dr),
                    ("updated_u", sr, gr),
                    ("frozen_o", s, dr),
                    ("frozen_u", s, gr),
                ]
            }
            for off, i in enumerate(np.flatnonzero(test)):
                seed = (
                    [43217, int(ids[i]), r, n]
                    if ds in ("IPN", "Complete") or enc == "token"
                    else (29010 + i if r == 1 else 600000 + 10000 * r + i)
                )
                rng = np.random.default_rng(seed)
                p = np.argsort(rng.random((512, r * n)), axis=1) // r
                t = x[i]
                e = np.abs(t[:, None] - t[None, :]) @ w.T
                m = e.sum((0, 1)) / (n * (n - 1))
                d = np.diagonal(e, offset=1, axis1=0, axis2=1).mean(1)
                sum_scores = e[p[:, 1:], p[:, :-1]].sum(1)
                entry = dict(dataset=ds, encoder=enc, r=r, person=group[i])
                for name, factor in [("updated", 1 / a), ("frozen", 1.0)]:
                    for order, raw, f in [("o", d, a * factor), ("u", m, r * a * factor)]:
                        direct = actual[name + "_" + order][off]
                        np.testing.assert_allclose(direct, b + f * raw, rtol=1e-8, atol=1e-9)
                        pred = direct.argmax()
                        win, lo, hi = interval(b, raw)
                        changed = pred != win
                        if r > 1:
                            tied = (
                                abs(f - lo) < 1e-10
                                or abs(f - hi) < 1e-10
                                or np.isclose(
                                    np.sort(direct)[-2], direct.max(), atol=1e-10, rtol=0
                                )
                            )
                            err = int(not tied and (changed != (f < lo or f > hi)))
                            assert err == 0
                            tests.append(
                                (ds, enc, r, name, order, 1, int(changed), int(tied), err)
                            )
                        entry[name + "_" + order] = float(pred == y[i])
                    draws = (b + sum_scores * factor / (n * r - 1)).argmax(1)
                    entry[name + "_sampled"] = (draws == y[i]).mean()
                    entry[name + "_disagree"] = (draws != pred).mean()
                rows.append(entry)
    t = pd.DataFrame(rows)
    curves = []
    for r, v in t.groupby("r"):
        g = v.drop(columns=["dataset", "encoder", "r"]).groupby("person").mean()
        for name in ["updated", "frozen"]:
            g[name + "_loss"] = g[name + "_o"] - g[name + "_u"]
            g[name + "_draw_loss"] = g[name + "_o"] - g[name + "_sampled"]
        for var in ["loss", "draw_loss", "o", "u"]:
            g["delta_" + var] = g["updated_" + var] - g["frozen_" + var]
        z = g.delta_loss.to_numpy()
        leave = (z.sum() - z) / (len(z) - 1)
        curves.append(
            dict(
                dataset=ds,
                encoder=enc,
                r=r,
                people=len(g),
                clips=len(v),
                positive=int((z > 0).sum()),
                omit_min=min(leave),
                omit_max=max(leave),
                **summarise(g),
            )
        )
    sw = pd.DataFrame(
        tests,
        columns=["dataset", "encoder", "r", "policy", "order", "n", "switched", "ties", "errors"],
    )
    return (
        pd.DataFrame(curves),
        sw.groupby(["dataset", "encoder", "r", "policy", "order"], as_index=False).sum(),
    )


def run(tasks, encoders, ipn, out):
    out.mkdir(exist_ok=True)
    rows = []
    for ds in tasks:
        y, group, folds, ids, get = datasets(ds, ipn)
        for enc in encoders:
            q = check(ds, enc, np.array(get(enc), dtype="float64"), y, group, folds, ids)
            rows.append(q)
            print(
                q[0]
                .iloc[-1][
                    [
                        "dataset",
                        "encoder",
                        "updated_loss",
                        "frozen_loss",
                        "delta_loss",
                        "delta_loss_lo",
                        "delta_loss_hi",
                    ]
                ]
                .to_dict(),
                flush=True,
            )
    for key, t in zip(["scaling", "crossings"], zip(*rows)):
        pd.concat(t).to_csv(out / (key + ".csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipn", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("tables"))
    ap.add_argument("--datasets", nargs="+", default=["Weizmann", "KTH", "IPN", "Complete"])
    ap.add_argument("--encoders", nargs="+", default=["mobile", "resnet", "token"])
    a = ap.parse_args()
    with threadpool_limits(limits=1):
        run(a.datasets, a.encoders, a.ipn, a.out)
