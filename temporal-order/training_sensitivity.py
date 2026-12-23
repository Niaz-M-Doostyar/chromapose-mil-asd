"""Exploratory IPN training sensitivity. Remove one training participant, refit, keep every test clip.
This describes influence, not an interval or a new external replication. No individual outputs.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from inputs import infer, feature_pair
from scaling import datasets, means, train


def run(root, out):
    y, person, (te,), ids, get = datasets("IPN", root)
    who = np.unique(person[~te])
    assert len(set(person[te]) & set(who)) == 0

    def accuracy(sc, model, mat):
        ok = infer(sc, model, mat) == y[te, None]
        return np.mean([ok[person[te] == p].mean() for p in np.unique(person[te])])

    rows = []
    for enc in ["mobile", "resnet", "token", "swin"]:
        if enc == "swin":
            base, _, _ = feature_pair(enc, "IPN", ids, get("swin"), te)
            paired, _, shuffled = feature_pair(enc, "IPN", ids, get("swin2"), te, 2)
            ordered = paired[te, None]
            r = 2
        else:
            features = np.array(get(enc), dtype=float)
            base, g = means(features)
            r = 8
            n = features.shape[1]
            a = (n - 1) / (r * n - 1)
            paired = a * base
            ordered = paired[te, None]
            shuffled = (a * r) * g[te, None]

        def contrast(mask):
            original, model = train(base[mask], y[mask])
            updated = StandardScaler().fit(paired[mask])

            def loss(sc):
                return accuracy(sc, model, ordered) - accuracy(sc, model, shuffled)

            u, f = loss(updated), loss(original)
            return u, f, u - f

        reference = pd.read_csv(out / ("input_scaling.csv" if enc == "swin" else "scaling.csv"))
        ref = reference[(reference.dataset == "IPN") & (reference.r == r)]
        if enc != "swin":
            ref = ref[ref.encoder == enc]
        assert len(ref) == 1
        np.testing.assert_allclose(
            contrast(~te),
            ref[["updated_loss", "frozen_loss", "delta_loss"]].to_numpy()[0],
            atol=1e-10,
        )
        values = np.array([contrast((~te) & (person != p)) for p in who])
        row = dict(
            encoder=enc,
            r=r,
            refits=len(who),
            positive=int((values[:, 2] > 0).sum()),
            opposite=int(((values[:, 0] > 0) & (values[:, 1] < 0)).sum()),
        )
        for i, k in enumerate(["updated", "frozen", "difference"]):
            row[k + "_min"] = values[:, i].min()
            row[k + "_max"] = values[:, i].max()
        rows.append(row)
    result = pd.DataFrame(rows)
    print(result.round(5).to_string(index=False))
    result.to_csv(out / "training_sensitivity.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ipn", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("tables"))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.ipn, args.out)
