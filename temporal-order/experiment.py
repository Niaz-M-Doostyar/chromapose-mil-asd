"""Order tests on public video. All feature transformations that use other clips are fitted in training."""

import numpy as np, pandas as pd, hashlib, sys
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from scipy.spatial.distance import pdist, squareform

C = Path("private")
T = Path("tables")
T.mkdir(exist_ok=True)
MIDDLE = np.column_stack([np.arange(8), np.arange(8, 16)]).ravel()
INPUTS = ["mobile", "resnet", "video"]


def data(task):
    parts = {"KTH": ["d1", "d2", "d3", "d4"], "Weizmann": ["weizmann"], "DAVIS": ["davis"]}.get(
        task, [task]
    )
    f = [np.load(C / (k + ".npz"), allow_pickle=False) for k in parts]
    meta = pd.DataFrame(
        np.concatenate([a["meta"] for a in f]),
        columns="key split actor action n start digest".split(),
    )
    x = {k: np.concatenate([a[k] for a in f]).astype(float) for k in INPUTS}
    assert meta.digest.is_unique
    meta["scene"] = meta.key.str[-2:] if task == "KTH" else task
    if task == "DAVIS":
        assert len(meta) == 88 and sum(meta.split == "val") == 30
        meta = pd.concat(
            [meta.assign(action="chronological"), meta.assign(action="interleaved")],
            ignore_index=True,
        )
        for k, z in x.items():
            x[k] = np.concatenate(
                [z, z[:, [7, 8, 2, 3, 4, 5, 6, 0, 1]] if k == "video" else z[:, MIDDLE]], 0
            )
    return meta, x


def folds(task, m):
    if task == "Weizmann":
        masks = [np.asarray(m.actor == g) for g in sorted(m.actor.unique())]
    elif task.startswith("To-"):
        masks = [np.asarray(m.split == "target")]
    else:
        masks = [np.asarray(m.split == ("val" if task == "DAVIS" else "test"))]
    for mask in masks:
        tr = np.where(~mask)[0]
        te = np.where(mask)[0]
        assert set(m.actor[tr]).isdisjoint(m.actor[te])
        assert set(m.action[tr]) == set(m.action[te])
        yield tr, te


def fit(a, y, c):
    sc = StandardScaler().fit(a)
    h = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, tol=1e-10).fit(
        sc.transform(a), y
    )
    w = h.coef_ / sc.scale_
    b = h.intercept_ - w @ sc.mean_
    if len(w) == 1:
        w = np.vstack([np.zeros_like(w), w])
        b = np.r_[0.0, b]
    return lambda x: x @ w.T + b, w, b, sc


def change(x):
    n = x.shape[1]
    assert n == 16
    D = np.mean(np.abs(np.diff(x, axis=1)), axis=1)
    G = np.einsum("n,pnf->pf", 2 * (2 * np.arange(n) + 1 - n) / (n * (n - 1)), np.sort(x, axis=1))
    for r in (2, 4, 8):
        test = np.repeat(x[:1], r, axis=1)
        m = n * r
        np.testing.assert_allclose(
            np.abs(np.diff(test, axis=1)).mean(1), D[:1] * (n - 1) / (m - 1), atol=1e-9
        )
        np.testing.assert_allclose(
            np.einsum(
                "n,pnf->pf", 2 * (2 * np.arange(m) + 1 - m) / (m * (m - 1)), np.sort(test, axis=1)
            ),
            G[:1] * r * (n - 1) / (m - 1),
            atol=1e-9,
        )
    return D, G


def mc(x, w, b, seed, N=512):
    n = len(x)
    rng = np.random.default_rng(seed)
    path = np.argsort(rng.random((N, n)), axis=1)
    e = np.abs(x[:, None, :] - x[None, :, :]) @ w.T
    return e[path[:, :-1], path[:, 1:]].mean(1) + b


def predict_frame(x, y, tr, te, c, perms, davis):
    d, g = change(x)
    f, w, b, sc = fit(d[tr], y[tr], c)
    q, _, _, new = fit(g[tr], y[tr], c)
    rec = {
        "Ordered": f(d[te]),
        "Fixed": f(g[te]),
        "Centred": f(g[te]) - (f(g[tr]) - f(d[tr])).mean(0),
        "Scaled": f(sc.inverse_transform(new.transform(g[te]))),
        "Refit": q(g[te]),
        "Mean": fit(x[tr].mean(1), y[tr], c)[0](x[te].mean(1)),
        "Reverse": f(change(x[te, ::-1])[0]),
    }
    np.testing.assert_allclose(rec["Reverse"], rec["Ordered"], atol=1e-9)
    # Check analytic scaling against actual replication of all frames and complete refitting
    for r in [2, 4, 8]:
        a = 15 / (16 * r - 1)
        h, _, _, u = fit(a * d[tr], y[tr], c)
        j, _, _, v = fit(r * a * g[tr], y[tr], c)
        for name, value in [
            ("Ordered", h(a * d[te])),
            ("Refit", j(r * a * g[te])),
            ("Scaled", h(u.inverse_transform(v.transform(r * a * g[te])))),
        ]:
            assert np.array_equal(rec[name].argmax(1), value.argmax(1)), (name, r)
        rec["Fixed x" + str(r)] = h(r * a * g[te])
        np.testing.assert_allclose(
            u.transform(r * a * g[te])[:, sc.var_ > 0],
            sc.transform(r * g[te])[:, sc.var_ > 0],
            atol=1e-7,
            rtol=1e-7,
        )
        # The intercept and slopes are identical algebraically. Test the decisions of finite-tolerance refits.
        assert np.array_equal(h(r * a * g[te]).argmax(1), f(r * g[te]).argmax(1))
    if perms:
        vals = []
        for i in te:
            # DAVIS twins get exactly the same sampled physical order
            k = i % (len(x) // 2) if davis else i
            vals.append(mc(x[k], w, b, 29010 + k))
        rec["Sampled"] = np.stack(vals, 1)
    return rec


def predict_video(x, y, tr, te, c):
    a = x[:, 0]
    train = x[tr, 2]
    z = x[te, 3:7].transpose(1, 0, 2)
    h, w, b, sc = fit(a[tr], y[tr], c)
    j, _, _, new = fit(train, y[tr], c)
    matched = sc.inverse_transform(new.transform(z.reshape(-1, z.shape[-1]))).reshape(z.shape)
    return {
        "Ordered": h(a[te]),
        "Reverse": h(x[te, 1]),
        "Sampled": h(z),
        "Centred": h(z) - (h(train) - h(a[tr])).mean(0),
        "Scaled": h(matched),
        "Refit": j(z),
        "Mean logits": h(z).mean(0),
    }


def evaluate(task, m, X, c=0.01):
    y = np.unique(m.action, return_inverse=True)[1].reshape(-1)
    rows = []
    for fold, (tr, te) in enumerate(folds(task, m)):
        for name, x in X.items():
            rec = (
                predict_video(x, y, tr, te, c)
                if name == "video"
                else predict_frame(x, y, tr, te, c, c == 0.01, task == "DAVIS")
            )
            base = rec["Ordered"].argmax(-1)
            for method, logits in rec.items():
                pred = logits.argmax(-1).reshape(-1, len(te))
                assert np.isfinite(logits).all()
                correct = (pred == y[te]).mean(0)
                change = (pred != base).mean(0)
                if task == "DAVIS" and method in [
                    "Refit",
                    "Centred",
                    "Scaled",
                    "Fixed",
                    "Mean",
                    "Sampled",
                ]:
                    assert correct.mean() == 0.5, (name, method, correct.mean())
                for j, k in enumerate(te):
                    rows.append(
                        [
                            task,
                            c,
                            name,
                            fold,
                            method,
                            k,
                            m.actor[k],
                            m.action[k],
                            m.scene[k],
                            correct[j],
                            change[j],
                            len(pred),
                            int(base[j] == y[k]),
                        ]
                    )
    return pd.DataFrame(
        rows,
        columns="task C encoder fold method idx actor label scene correct changed draws baseline".split(),
    )


def combine(target):
    a, A = data("KTH")
    b, B = data("Weizmann")

    def select(meta, X, k):
        mask = meta.action.isin(["walk", "run", "walking", "running"])
        z = meta[mask].copy()
        z.action = z.action.map({"walk": "walk", "run": "run", "walking": "walk", "running": "run"})
        z["split"] = "target" if k == target else "fit"
        z["actor"] = k + "_" + z.actor
        return z, {j: v[mask] for j, v in X.items()}

    u, U = select(a, A, "KTH")
    v, V = select(b, B, "Weizmann")
    return pd.concat([u, v], ignore_index=True), {k: np.concatenate([U[k], V[k]]) for k in INPUTS}


def report(R, task):
    R.to_csv(C / (task + "_pred.csv"), index=False)
    rec = []
    effects = []
    units = []
    for (study, c, encoder), s in R.groupby(["task", "C", "encoder"]):
        unit = s.groupby(["actor", "method"]).correct.mean().unstack().sort_index()
        counts = s.groupby(["actor", "method"]).size().unstack().sort_index()
        ch = s.groupby(["actor", "method"]).changed.mean().unstack().sort_index()
        rng = np.random.default_rng(4957)
        draws = rng.integers(0, len(unit), (20000, len(unit)))
        for name in unit:
            v = unit[name].to_numpy()
            lo, hi = np.percentile(v[draws].mean(1), [2.5, 97.5])
            q = s[s.method == name]
            rec.append(
                [
                    study,
                    c,
                    encoder,
                    name,
                    len(unit),
                    len(q),
                    v.mean(),
                    lo,
                    hi,
                    ch[name].mean(),
                    q.correct.mean(),
                    q.correct.sum(),
                    q.draws.iloc[0],
                ]
            )
            for ix, (a, score) in enumerate(unit[name].items()):
                units.append(
                    [
                        study,
                        c,
                        encoder,
                        name,
                        ix + 1,
                        int(counts.loc[a, name]),
                        score,
                        ch.loc[a, name],
                    ]
                )
        fixed = "Sampled" if encoder == "video" else "Fixed"
        for name, compare in [
            ("Ordered", fixed),
            ("Ordered", "Refit"),
            ("Refit", fixed),
            ("Centred", fixed),
            ("Scaled", fixed),
            ("Ordered", "Reverse"),
            ("Fixed", "Fixed x8"),
            ("Fixed", "Sampled"),
            ("Ordered", "Mean"),
            ("Mean logits", "Sampled"),
        ]:
            if name not in unit or compare not in unit:
                continue
            v = (unit[name] - unit[compare]).to_numpy()
            lo, hi = np.percentile(v[draws].mean(1), [2.5, 97.5])
            delete = (v.sum() - v) / (len(v) - 1)
            effects.append(
                [
                    study,
                    c,
                    encoder,
                    name,
                    compare,
                    v.mean(),
                    lo,
                    hi,
                    (v > 1.0e-10).sum(),
                    (v < -1.0e-10).sum(),
                    len(v),
                    delete.min(),
                    delete.max(),
                ]
            )
    for filename, rows, cols in [
        (
            "scores",
            rec,
            "dataset C encoder method groups clips estimate lower upper disagreement pooled effective_correct draws",
        ),
        (
            "effects",
            effects,
            "dataset C encoder first second change lower upper positive negative groups leave_min leave_max",
        ),
        ("groups", units, "dataset C encoder method group clips accuracy disagreement"),
    ]:
        df = pd.DataFrame(rows, columns=cols.split())
        df.to_csv(T / (task + "_" + filename + ".csv"), index=False)
        if filename == "scores":
            print(
                df[df.C == 0.01]
                .pivot(index="encoder", columns="method", values="estimate")
                .round(4)
                .to_string(),
                flush=True,
            )


def run(task):
    m, x = combine(task[3:]) if task.startswith("To-") else data(task)
    assert m.digest.nunique() == len(m) / (2 if task == "DAVIS" else 1)
    L = [0.01] if task.startswith("To-") else [0.01, 0.001, 0.1]
    print(task, len(m), flush=True)
    r = pd.concat([evaluate(task, m, x, c) for c in L], ignore_index=True)
    report(r, task)
    if task == "KTH":
        z = r[(r.C == 0.01)].groupby(["encoder", "scene", "method"]).correct.mean()
        z.to_csv(T / "contexts.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for t in sys.argv[1:] or ["Weizmann", "DAVIS", "KTH", "To-Weizmann", "To-KTH"]:
            run(t)
