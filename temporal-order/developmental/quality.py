"""Integrity checks and aggregate agreement statistics for the article."""

from order import *


def verify(root):
    m = pd.read_csv(root / "results/nested_features/predictions.csv").sort_values("child_id")
    a = np.load(d / "order.npz")
    b = np.load(d / "infant.npz")
    out = []
    tab = []
    summary = []
    for k in ["VGG", "MobileNet", "ResNet", "Geometry", "I3D"]:
        o = np.load(d / f"{k}_full.npz")
        y = o["y"]
        z = o["s"]
        assert np.isfinite(z).all()
        f = m.fold.to_numpy().copy() if k != "I3D" else np.full(len(y), -1)
        if k == "I3D":
            for j, (train, te) in enumerate(
                StratifiedKFold(5, shuffle=True, random_state=2212).split(y, y)
            ):
                f[te] = j
        assert np.all(f >= 0)
        for j in range(5):
            ix = f == j
            assert np.ptp((z[1] - z[2])[ix]) < 1e-8
            auc = [roc_auc_score(y[ix], s[ix]) for s in z]
            assert abs(auc[1] - auc[2]) < 1e-10
            out.append([k, j, int(sum(ix)), int(sum(y[ix])), *auc, (z[1] - z[2])[ix].mean()])
        for t, score in zip(["Ordered", "Fixed", "Centred", "Refit"], z):
            for lbl in [0, 1]:
                for j in [0, 1]:
                    for i in [0, 1]:
                        tab.append(
                            [
                                k,
                                t,
                                lbl,
                                j,
                                i,
                                int(((y == lbl) & ((z[0] >= 0) == j) & ((score >= 0) == i)).sum()),
                            ]
                        )
        u = z[1] - z[0]
        summary.append([k, *np.percentile(u, [25, 50, 75]), np.mean(u > 0)])
    pd.DataFrame(
        out,
        columns=[
            "feature",
            "fold",
            "n",
            "positive_count",
            "ordered_auc",
            "fixed_auc",
            "centred_auc",
            "refit_auc",
            "correction",
        ],
    ).to_csv("within_fold.csv", index=False)
    pd.DataFrame(
        tab,
        columns=[
            "feature",
            "method",
            "label",
            "ordered_prediction",
            "comparison_prediction",
            "count",
        ],
    ).to_csv("decisions.csv", index=False)
    pd.DataFrame(summary, columns=["feature", "q1", "median", "q3", "fraction_positive"]).to_csv(
        "shifts.csv", index=False
    )
    assert sum(a["ids"] == m.child_id.to_numpy()) == 160
    # Ensure no duplicate feature matrices between external folds
    for name, x in [
        ("VGG", a["VGG"]),
        ("Geometry", a["Geometry"]),
        ("MobileNet", a["MobileNet"]),
        ("ResNet", a["ResNet"]),
        ("I3D", b["I3D"]),
    ]:
        assert len(np.unique(x, axis=0)) == len(x)
    w = pd.read_csv("estimates.csv")
    w = w[w.C == 0.01].pivot(index=["feature", "repeat"], columns="method", values="BA")
    w["refit_minus_ordered"] = w.Refit - w.Ordered
    w["fixed_minus_ordered"] = w.Fixed - w.Ordered
    print(
        w.groupby("feature")
        .agg(
            {
                "refit_minus_ordered": ["min", "max", "mean"],
                "fixed_minus_ordered": ["min", "max", "mean"],
            }
        )
        .to_string()
    )
    print(pd.read_csv("within_fold.csv").groupby("feature").mean().round(4).to_string())
    print(pd.read_csv("shifts.csv").round(3))
    print(pd.read_csv("permutation_validation.csv").iloc[:, :9].round(5).to_string())


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
