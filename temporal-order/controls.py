"""Post hoc controls for the two discovery collections, DAVIS and developmental examples."""

from pathlib import Path
import argparse, hashlib, zipfile, itertools
import pandas as pd
import numpy as np
import cv2
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

args = argparse.ArgumentParser()
args.add_argument("--analysis", type=Path, required=True)
args.add_argument("--davis", type=Path)
args.add_argument("--labels", type=Path)
args.add_argument("--out", type=Path, default=Path("tables"))
a = args.parse_args()
a.out.mkdir(exist_ok=True)


def read(f):
    return pd.read_csv(a.analysis / f)


def save(file, l):
    t = pd.DataFrame(l)
    t.to_csv(a.out / (file + ".csv"), index=False)
    print(file, t.round(6).to_string(index=False), flush=True)


def readcache(task):
    ar = [
        np.load(a.analysis / "private" / (k + ".npz"), allow_pickle=False)
        for k in (["weizmann"] if task == "Weizmann" else ["d1", "d2", "d3", "d4"])
    ]
    return [np.concatenate([b[k] for b in ar]) for k in ["meta", "video", "resnet", "mobile"]]


def fit(X, y):
    s = StandardScaler().fit(X)
    clf = LogisticRegression(class_weight="balanced", C=0.01, max_iter=3000, tol=1e-10).fit(
        s.transform(X), y
    )

    def logits(y):
        return clf.decision_function(s.transform(y.reshape(-1, y.shape[-1]))).reshape(
            (*y.shape[:-1], len(clf.classes_))
        )

    return logits


def ci(x):
    idx = np.random.default_rng(4957).integers(0, len(x), (20000, len(x)))
    return np.quantile(np.asarray(x)[idx].mean(1), [0.025, 0.975])


def action(ds):
    M, V, R, L = readcache(ds)
    _, y = np.unique(M[:, 3], return_inverse=True)
    V = V.astype(float)
    actors = M[:, 2]
    if ds == "Weizmann":
        splits = [actors == g for g in np.unique(actors)]
    else:
        mask = np.isin(actors, ["person%02d" % i for i in (2, 3, 5, 6, 7, 8, 9, 10, 22)])
        assert (mask == (M[:, 1] == "test")).all()
        splits = [mask]
    assert len(set(M[:, 6])) == len(M)
    seen = np.zeros(len(M), dtype=int)
    preds = []
    deltas = []
    switches = []
    single = []
    for mask in splits:
        seen[mask] += 1
        assert not set(actors[mask]).intersection(actors[~mask])
        train = ~mask
        ordered = fit(V[train, 0], y[train])
        refit = fit(V[train, 2], y[train])
        to = V[mask, 0]
        tu = V[mask, 3:7]
        yy = y[mask]
        oo = ordered(to).argmax(-1)
        uo = refit(to).argmax(-1)
        ou = ordered(tu).argmax(-1)
        uu = refit(tu).argmax(-1)
        correct = pd.DataFrame(
            {
                "actor": actors[mask],
                "OO": oo == yy,
                "OU": (ou == yy[:, None]).mean(1),
                "UO": uo == yy,
                "UU": (uu == yy[:, None]).mean(1),
                "different": (uu != oo[:, None]).mean(1),
            }
        )
        preds.append(correct)
        deltas.append(
            pd.DataFrame(
                (uu == yy[:, None]).astype(float) - (ou == yy[:, None]).astype(float)
            ).assign(actor=actors[mask])
        )
        for name, Z in [("resnet", R), ("mobile", L)]:
            x = Z.astype("float64")
            D = np.abs(x[:, :-1] - x[:, 1:]).mean(1)
            G = np.zeros_like(D)
            for i, j in itertools.combinations(range(16), 2):
                G += np.abs(x[:, i] - x[:, j]) / 120
            predict = fit(D[train], y[train])
            b = predict(np.zeros((1, x.shape[-1])))[0]
            slope = predict(G[mask]) - b
            win = (b + slope).argmax(1)
            advantage = slope - slope[np.arange(len(win)), win, None]
            at_equal = np.full_like(slope, np.inf)
            np.divide(b[win, None] - b, advantage, where=advantage > 0, out=at_equal)
            first = at_equal.min(1)
            for r in [2, 4, 8]:
                d = 15 / (16 * r - 1)
                h = fit(d * D[train], y[train])
                sw = h(d * r * G[mask]).argmax(-1) != win
                switches.append(
                    dict(
                        dataset=ds,
                        encoder=name,
                        copies=r,
                        n=len(sw),
                        changes=sw.sum(),
                        errors=(sw != (r > first)).sum(),
                        ties=(np.abs(first - r) < 1e-8).sum(),
                    )
                )
            for mdl, T in [
                ("single_frame_8", x[:, 7]),
                ("mean_frames", x.mean(1)),
                ("ordered_abs", D),
                ("unordered_abs", G),
            ]:
                pred = fit(T[train], y[train])(T[mask]).argmax(-1)
                single.append(
                    pd.DataFrame(
                        dict(encoder=name, method=mdl, correct=pred == yy, actor=actors[mask])
                    )
                )
    tab = pd.concat(preds)
    assert seen.max() == 1 and (tab.shape[0] == (93 if ds == "Weizmann" else 216))
    u = tab.groupby("actor").mean()
    assert len(u) == 9
    expected = read("tables/cross_orders.csv").query("dataset==@ds and encoder=='video'").iloc[0]
    for k in ["OO", "OU", "UO", "UU"]:
        assert abs(u[k].mean() - expected[k]) < 1e-8
    gains = u.UU - u.OU
    bounds = ci(gains)
    loss = ci(u.OO - u.UU)
    exc = u.OO - u.OU + u.UU - 1
    bd = ci(exc)
    by_draw = pd.concat(deltas).groupby("actor").mean().mean()
    vs = np.load(a.analysis / "private" / (ds + "_extra.npz"))
    ix = vs["indices"]
    h = vs["H"][:, :, ix]
    h0 = h[0, 0]
    hs = h[0, 2:]
    tf_change = hs.argmax(-1) != h0.argmax(-1)[None, :]
    out = dict(
        dataset=ds,
        n=len(tab),
        units=len(u),
        **u.mean().to_dict(),
        gain=gains.mean(),
        lower=bounds[0],
        upper=bounds[1],
        positive=(gains > 0).sum(),
        min_gain=gains.min(),
        max_gain=gains.max(),
        min_draw_gain=by_draw.min(),
        max_draw_gain=by_draw.max(),
        residual=(u.OO - u.UU).mean(),
        lo=loss[0],
        hi=loss[1],
        excess=exc.mean(),
        excess_lo=bd[0],
        excess_hi=bd[1],
        transformer_switched=int(tf_change.sum()),
        transformer_decisions=int(tf_change.size),
        transformer_max_logit_diff=np.abs(hs - h0).max(),
    )
    sw = pd.DataFrame(switches).groupby(["dataset", "encoder", "copies"], as_index=False).sum()
    b = pd.concat(single).groupby(["encoder", "actor", "method"]).correct.mean().unstack("method")
    b["gap_mean_vs_ordered"] = b.mean_frames - b.ordered_abs
    m = b.groupby("encoder").mean().reset_index()
    m.insert(0, "dataset", ds)
    return out, sw, m


def clinical():
    t = read("clinical/estimates.csv").query('C==0.01 and feature=="VGG"')
    rows = []
    for rep, r in t.groupby("repeat"):
        f = r.set_index("method")
        rows.append(
            dict(
                split=rep,
                ordered=f.loc["Ordered", "BA"],
                centred=f.loc["Centred", "BA"],
                refit=f.loc["Refit", "BA"],
                same_matrix=int(
                    (
                        f.loc["Ordered", ["TN", "FP", "FN", "TP"]]
                        == f.loc["Centred", ["TN", "FP", "FN", "TP"]]
                    ).all()
                ),
                switched=round(160 * f.loc["Centred", "disagree"]),
            )
        )
    save("partition_sensitivity", rows)
    if a.labels:
        d = pd.read_csv(a.labels)
        assert d.groupby("sub_id").asd_36.nunique().eq(1).all()
        v = d[d.visit == 12]
        save(
            "infant_labels",
            [
                dict(
                    all_children=d.sub_id.nunique(),
                    all_positive=d[d.asd_36 == "ASD"].sub_id.nunique(),
                    visit12_children=v.sub_id.nunique(),
                    visit12_positive=v[v.asd_36 == "ASD"].sub_id.nunique(),
                )
            ],
        )


def davis():
    # Single untrained control. The all-pair mean is the exact expectation under random order.
    with open(a.davis, "rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492"
        )
    rows = []
    with zipfile.ZipFile(a.davis) as archive:
        for part in ["train", "val"]:
            keys = archive.read("DAVIS/ImageSets/2017/" + part + ".txt").decode().splitlines()
            p = []
            for k in keys:
                if k in ["drift-turn", "motocross-bumps"]:
                    continue
                names = sorted(
                    n
                    for n in archive.namelist()
                    if n.startswith("DAVIS/JPEGImages/480p/" + k + "/") and n.endswith(".jpg")
                )
                start = (len(names) - 16) // 2

                # All colour channels are symmetrically pooled. RGB and BGR give the same distance.
                def small(n):
                    frame = cv2.imdecode(
                        np.frombuffer(archive.read(n), np.uint8), cv2.IMREAD_COLOR
                    )
                    return cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA).reshape(-1)

                X = np.stack([small(n) for n in names[start : start + 16]]).astype(float)
                G = pdist(X, metric="cityblock").mean() / X.shape[1]
                assert G > 0
                idx = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
                for label, frames in enumerate((X, X[idx])):
                    q = np.abs(np.diff(frames, axis=0)).mean() / G
                    p.append((q, label, int(q >= 1) == label))
            x = np.array(p)
            assert len(x) == (60 if part == "val" else 116)
            rows.append(
                dict(
                    partition=part,
                    scenes=len(x) // 2,
                    n=len(x),
                    correct=int(x[:, 2].sum()),
                    accuracy=x[:, 2].mean(),
                    chron_correct=int(x[::2, 2].sum()),
                    alternate_correct=int(x[1::2, 2].sum()),
                    median_chron=np.median(x[::2, 0]),
                    median_interleaved=np.median(x[1::2, 0]),
                )
            )
    save("davis_pixel_control", rows)


def moments():
    rng = np.random.default_rng(188)
    errs = []
    for n in range(2, 9):
        h = rng.normal(size=(n, n))
        h = h + h.T
        np.fill_diagonal(h, 0)
        A = h.sum() / 2
        B = (h * h).sum() / 2
        Q = (h.sum(1) ** 2).sum()
        t = np.asarray(
            [sum(h[i, j] for i, j in zip(x, x[1:])) for x in itertools.permutations(range(n))]
        )
        v = 2 * B / n - 2 * Q / n / (n - 1) + 4 * A * A / n**2 / (n - 1)
        errs.append([n, len(t), abs(t.mean() - 2 * A / n), abs(t.var() - v)])
    assert np.max(np.array(errs)[:, 2:]) < 1e-10
    save(
        "moments",
        pd.DataFrame(errs, columns=["n", "permutations", "mean_error", "variance_error"]),
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        if (a.analysis / "clinical/estimates.csv").is_file():
            clinical()
        moments()
        if a.davis:
            davis()
        rows = [action(ds) for ds in ("Weizmann", "KTH")]
        save("video_audit", [r[0] for r in rows])
        save("switch_audit", pd.concat([r[1] for r in rows]))
        save("frame_baselines", pd.concat([r[2] for r in rows]))
