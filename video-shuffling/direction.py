"""Exploratory audit control. Does a video probe distinguish recorded order from reversal?
This is a constructed task, evaluated once on the same source splits as the paper.
"""

import argparse
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ap = argparse.ArgumentParser()
ap.add_argument("--analysis", type=Path, required=True)
ap.add_argument("--out", type=Path, default=Path("audit-results"))
a = ap.parse_args()
a.out.mkdir(exist_ok=True)


def task(name, parts):
    arr = [np.load(a.analysis / "private" / (k + ".npz")) for k in parts]
    m = np.concatenate([q["meta"] for q in arr])
    v = np.concatenate([q["video"] for q in arr]).astype("float64")
    groups = m[:, 2]
    if name == "Weizmann":
        splits = [groups == g for g in np.unique(groups)]
    else:
        splits = [m[:, 1] == ("val" if name == "DAVIS" else "test")]
    # The video columns 0 and 1 contain the actual chronological and reversed inputs.
    n = len(m)
    x = np.vstack([v[:, 0], v[:, 1]])
    y = np.repeat([0, 1], n)
    out = []
    for te in splits:
        tr = ~te
        assert not np.intersect1d(groups[tr], groups[te]).size
        T = np.tile(te, 2)
        s = StandardScaler().fit(x[~T])
        h = LogisticRegression(C=0.01, class_weight="balanced", tol=1e-10, max_iter=3000).fit(
            s.transform(x[~T]), y[~T]
        )
        h0 = h.decision_function(s.transform(v[te, 0]))
        h1 = h.decision_function(s.transform(v[te, 1]))
        out.append(
            pd.DataFrame(
                {
                    "unit": groups[te],
                    "forward": h0 < 0,
                    "reverse": h1 >= 0,
                    "pair_ordered": h1 > h0,
                }
            )
        )
    t = pd.concat(out)
    g = t.groupby("unit").mean()
    acc = (g.forward + g.reverse) / 2
    bounds = np.quantile(
        np.random.default_rng(4957).choice(acc.to_numpy(), (20000, len(acc))).mean(1),
        [0.025, 0.975],
    )
    return dict(
        dataset=name,
        units=len(g),
        pairs=len(t),
        assigned_accuracy=acc.mean(),
        lower=bounds[0],
        upper=bounds[1],
        forward=g.forward.mean(),
        reverse=g.reverse.mean(),
        pair_ordered=g.pair_ordered.mean(),
    )


with threadpool_limits(1):
    d = pd.DataFrame(
        [
            task("Weizmann", ["weizmann"]),
            task("KTH", ["d1", "d2", "d3", "d4"]),
            task("DAVIS", ["davis"]),
        ]
    )
    print(d.round(5).to_string(index=False))
    d.to_csv(a.out / "reversal_control.csv", index=False)
