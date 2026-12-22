"""Independent consistency checks on aggregate tables saved by the analysis."""

from pathlib import Path
import json, sys
import numpy as np
import pandas as pd


def check():
    root = Path("tables")
    ref = {
        "Weizmann": [0.871794871795, 0.542948717949, 0.845726495726, 0.526495726496],
        "KTH": [184 / 216, 536 / 864, 732 / 864, 140 / 216],
        "DAVIS": [1, 0.5, 0.5, 0.5],
    }
    reciprocal = pd.read_csv(root / "cross_orders.csv")
    contrasts = pd.read_csv(root / "comparisons.csv")
    for ds, s in ref.items():
        row = reciprocal.query("dataset == @ds and encoder == 'video'").iloc[0]
        np.testing.assert_allclose(row[["OO", "OU", "UU", "UO"]].to_numpy(float), s, atol=1.0e-9)
        net = pd.read_csv(root / (ds + "_networks.csv"), dtype={"train": str})
        np.testing.assert_allclose(
            net.query("encoder == 'R(2+1)D' and train == '0'").accuracy, [s[2]]
        )
        trans = net.query(
            "encoder == 'Transformer' and train == 'ordered' and test == 'ordered'"
        ).accuracy
        np.testing.assert_allclose(
            trans, [{"Weizmann": 0.8410256410256411, "KTH": 0.7685185185185186, "DAVIS": 0.5}[ds]]
        )
        groups = pd.read_csv(root / (ds + "_groups.csv"))
        scores = pd.read_csv(root / (ds + "_scores.csv"))
        for (enc, c), g in groups.groupby(["encoder", "C"]):
            z = g.pivot(index="group", columns="method", values="accuracy")
            assert len(z) == (30 if ds == "DAVIS" else 9)
            means = scores.query("C == @c and encoder == @enc").set_index("method").estimate
            np.testing.assert_allclose(z.mean(), means.loc[z.columns], atol=1e-10)
            fixed = z["Sampled" if enc == "video" else "Fixed"]
            if ds == "DAVIS":
                np.testing.assert_allclose(fixed, 0.5)
                np.testing.assert_allclose(z.Refit, 0.5)
            gain = z.Refit - fixed
            if c == 0.01 and ds != "DAVIS":
                assert (gain > 0).all()
            rng = np.random.default_rng(4957)
            boot = rng.choice(gain.to_numpy(), (20000, len(gain))).mean(1)
            expected = np.r_[gain.mean(), np.percentile(boot, [2.5, 97.5])]
            estimate = contrasts.query(
                "dataset == @ds and C == @c and encoder == @enc and comparison=='regained'"
            )
            np.testing.assert_allclose(
                estimate[["estimate", "lower", "upper"]].to_numpy()[0], expected, atol=1.0e-10
            )
    switch = (
        pd.read_csv(root / "switches.csv")
        .query("copies==8")
        .set_index(["dataset", "encoder"])
        .switched
    )
    for ds, n in [("Weizmann", [40, 42]), ("KTH", [80, 78])]:
        assert switch.loc[ds].loc[["mobile", "resnet"]].tolist() == n
    for target, p in [("To-Weizmann", [0.5138888888888888, 2 / 3]), ("To-KTH", [0.52125, 0.80625])]:
        df = (
            pd.read_csv(root / (target + "_scores.csv"))
            .query("encoder=='video'")
            .set_index("method")
        )
        np.testing.assert_allclose(df.loc[["Sampled", "Refit"], "estimate"], p)
    print(
        "PASS: group estimates, paired resampling, neural and reciprocal tests, repetition and transfer."
    )


def developmental():
    root = Path("clinical")
    a = pd.read_csv(root / "decisions.csv").query("feature=='VGG' and method=='Centred'")
    assert a["count"].sum() == 160
    assert a[a.ordered_prediction != a.comparison_prediction]["count"].tolist() == [10] * 4
    np.testing.assert_array_equal(
        a.groupby(["label", "ordered_prediction"])["count"].sum(),
        a.groupby(["label", "comparison_prediction"])["count"].sum(),
    )
    b = (
        pd.read_csv(root / "estimates.csv")
        .query("C==.01 and repeat==0")
        .pivot(index="feature", columns="method", values="BA")
    )
    np.testing.assert_allclose(
        b.loc["VGG", ["Ordered", "Fixed", "Centred", "Refit"]],
        [103 / 160, 86 / 160, 103 / 160, 107 / 160],
    )
    np.testing.assert_allclose(b.loc["I3D", ["Ordered", "Refit"]], [0.4699074074, 0.5092592593])
    v = pd.read_csv(root / "permutation_validation.csv").set_index("feature")
    assert np.isclose(v.loc["VGG", "MC_sign_disagreement"] * 160 * 512, 1)
    assert (v.MC_BA.between(v.lower_BA, v.upper_BA)).all()
    assert json.loads((root / "synthetic.json").read_text()) == {
        "amplitude": [1, 0.5, 1, 1],
        "order": [1, 0.5, 0.5, 0.5],
    }
    print("PASS: paired transition counts, developmental summaries and synthetic checks.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    check()
    if Path("clinical/decisions.csv").is_file():
        developmental()
    else:
        print("No developmental summaries supplied. Only the additional benchmarks were checked.")
