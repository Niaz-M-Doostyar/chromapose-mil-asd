"""Held-out accuracy under actual input orders. No analytical permutation means here."""

from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from ipn import schedule
from scaling import train, datasets, summarise
import argparse


def feature_pair(name, ds, ids, values, te, r=1):
    ordered = []
    shuffled = []
    for i, z in enumerate(values):
        if name in ["video", "swin"]:
            ordered.append(z[0])
            if ds in ("IPN", "Complete"):
                shuffled.append(z[1:5] if te[i] else z[1:2])
            else:
                shuffled.append(z[2:6] if te[i] else z[1:2])
        else:
            a = z.astype(float)
            p = schedule(ids[i], 1)
            ordered.append(np.abs(np.diff(a, axis=0)).mean(0))
            shuffled.append(np.abs(np.diff(a[p[1:] if te[i] else p[:1]], axis=1)).mean(1))
    return (
        np.asarray(ordered, dtype=float),
        np.stack([q[0] for i, q in enumerate(shuffled) if not te[i]]).astype(float),
        np.stack([q for i, q in enumerate(shuffled) if te[i]]).astype(float),
    )


def infer(s, h, a):
    return h.predict(s.transform(a.reshape(-1, a.shape[-1]))).reshape(a.shape[:-1])


def run(ds, ipn):
    y, people, folds, ids, get = datasets(ds, ipn)
    combined = []
    conf = []
    raw = []
    static = []

    def cm(key, setting, yy, p):
        if ds != "IPN":
            return
        aa = confusion_matrix(
            np.broadcast_to(yy[:, None], p.shape).ravel(), p.ravel(), labels=np.arange(4)
        )
        assert aa.sum() == p.size
        for i, row in enumerate(aa):
            conf.append([key, setting, p.shape[1], i, *row])

    for name in (
        ["mobile", "resnet", "pixels", "video", "swin"] if ds in ("IPN", "Complete") else ["swin"]
    ):
        values = get(name)
        if name == "swin":
            dup = get("swin2")
        for te in folds:
            o, tr_u, te_u = feature_pair(name, ds, ids, values, te)
            assert te_u.shape[1] == 4
            h = train(o[~te], y[~te])
            j = train(tr_u, y[~te])
            yy = y[te]
            out = dict(dataset=ds, encoder=name, actor=people[te])
            for key, model, x in [
                ("OO", h, o[te, None]),
                ("OU", h, te_u),
                ("UO", j, o[te, None]),
                ("UU", j, te_u),
            ]:
                predicted = infer(*model, x)
                out[key] = (predicted == yy[:, None]).mean(1)
                cm(name, key, yy, predicted)
            if ds in ("IPN", "Complete") and name in ["swin", "video"]:
                rev = np.stack([values[i][-1] for i in np.flatnonzero(te)]).astype(float)
                p = infer(*h, rev[:, None])
                cm(name, "reverse", yy, p)
                static.append(
                    pd.DataFrame(
                        dict(
                            dataset=ds,
                            encoder=name,
                            condition="reverse",
                            actor=people[te],
                            correct=(p[:, 0] == yy),
                        )
                    )
                )
            if name in ["mobile", "resnet"]:
                for key, x in [
                    ("eighth", np.array(values)[:, 7]),
                    ("mean", np.array(values, dtype=float).mean(1)),
                ]:
                    model = train(x[~te].astype(float), y[~te])
                    p = infer(*model, x[te, None].astype(float))
                    cm(name, key, yy, p)
                    static.append(
                        pd.DataFrame(
                            dict(
                                dataset=ds,
                                encoder=name,
                                condition=key,
                                actor=people[te],
                                correct=p[:, 0] == yy,
                            )
                        )
                    )
            combined.append(pd.DataFrame(out))
            if name == "swin":
                for r, f in [(1, values), (2, dup)]:
                    z, u, v = feature_pair(name, ds, ids, f, te, r)
                    t = StandardScaler().fit(z[~te])
                    assert u.shape[0] == sum(~te)
                    row = dict(dataset=ds, r=r, actor=people[te])
                    for key, sc in [("updated", t), ("frozen", h[0])]:
                        for order, x in [("o", z[te, None]), ("u", v)]:
                            p = infer(sc, h[1], x)
                            row[key + "_" + order] = (p == yy[:, None]).mean(1)
                            if r == 2:
                                cm(name, "2_" + key + "_" + order, yy, p)
                        row[key + "_loss"] = row[key + "_o"] - row[key + "_u"]
                    row["delta_loss"] = row["updated_loss"] - row["frozen_loss"]
                    raw.append(pd.DataFrame(row))

    def group(rows, keys):
        if not rows:
            return pd.DataFrame()
        reports = []
        for idx, a in pd.concat(rows).groupby(keys):
            b = a.drop(columns=keys).groupby("actor").mean().astype(float)
            if "OO" in b:
                b["gain"] = b.UU - b.OU
                b["loss"] = b.OO - b.OU
                b["residual"] = b.OO - b.UU
            reports.append(
                dict(zip(keys, idx)) | dict(people=len(b), clips=len(a), **summarise(b))
            )
        return pd.DataFrame(reports)

    return (
        group(combined, ["dataset", "encoder"]),
        group(raw, ["dataset", "r"]),
        group(static, ["dataset", "encoder", "condition"]),
        pd.DataFrame(
            conf,
            columns=["encoder", "condition", "draws", "actual", "up", "down", "left", "right"],
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipn", type=Path, default=Path("data"))
    ap.add_argument("--datasets", nargs="+", default=["Weizmann", "KTH", "IPN", "Complete"])
    ap.add_argument("--out", type=Path, default=Path("tables"))
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        results = [run(ds, a.ipn) for ds in a.datasets]
    for key, frames in zip(
        ["input_orders", "input_scaling", "ipn_controls", "ipn_confusion"], zip(*results)
    ):
        full = (
            pd.concat([x for x in frames if not x.empty], ignore_index=True)
            if any(not x.empty for x in frames)
            else None
        )
        if full is None:
            continue
        full.to_csv(a.out / (key + ".csv"), index=False)
        if key != "ipn_confusion":
            print(full.round(4).to_string(index=False))
