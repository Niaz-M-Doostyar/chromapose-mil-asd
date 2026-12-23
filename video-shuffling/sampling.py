"""Sensitivity to resampling real frames over the same interval. See SAMPLING.md."""

import argparse, re, hashlib, tempfile
from pathlib import Path
import torch, cv2, pandas as pd, numpy as np
from ipn import walk, metadata, CACHE
from selection import subset, DENSE
from encode import init, checksum
from scaling import train, means, summarise, datasets
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path("private/rates")


@torch.inference_mode()
def encode(file, spans, nets, ipn=False):
    # Spans have inclusive, zero-based endpoints. Check the 16-frame IPN selection again.
    by_id = {
        ix: [np.rint(np.linspace(lo, hi, n)).astype(int) for n in (16, 32)]
        for ix, lo, hi in spans
    }
    wanted = set(np.concatenate([p for seq in by_id.values() for p in seq]))
    cap = cv2.VideoCapture(str(file))
    buf = {}
    for i in range(max(wanted) + 1):
        assert cap.grab(), i
        if i in wanted:
            ok, b = cap.retrieve()
            assert ok
            buf[i] = b[:, :, ::-1]
    cap.release()
    for ix, lo, hi in spans:
        if ipn:
            with np.load(CACHE / f"{ix:04d}.npz") as base:
                assert base["source"] == checksum(file)
                assert (
                    base["frames"]
                    == hashlib.sha256(
                        np.stack([buf[i] for i in by_id[ix][0]]).tobytes()
                    ).hexdigest()
                )
        if hi - lo + 1 < 32:
            continue
        f = OUT / (str(ix) + ".npz")
        if f.exists():
            continue
        x = torch.from_numpy(np.stack([buf[i] for v in by_id[ix] for i in v])).permute(0, 3, 1, 2)
        y = torch.nn.functional.interpolate(
            x.float() / 255, (160, 160), mode="bilinear", align_corners=False
        )
        y = (y - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        z = {
            name: torch.cat([net(piece) for piece in y.split(16)]).numpy()
            for name, net in zip(["mobile", "resnet"], nets)
        }
        if ipn:
            with np.load(CACHE / f"{ix:04d}.npz") as old:
                for k in z:
                    np.testing.assert_allclose(z[k][:16], old[k], atol=1e-5, rtol=2e-5)
        temp = f.with_suffix(".tmp.npz")
        np.savez(temp, **z)
        temp.replace(f)


def prep(tasks, ipn, nets):
    OUT.mkdir(exist_ok=True, parents=True)
    ml = pd.read_csv("videos.csv")
    assert (
        checksum("refs/kth.txt")
        == "4a1287ee0318ea6662c74fe66d4cfdadeb627996d1c34ac2fed38e628ab1eb4b"
    )
    spans = {
        m[0]: (int(m[1]) - 1, int(m[2]) - 1)
        for m in re.findall(
            r"(person\d+_\w+_d\d)\s+frames\s+(\d+)-(\d+)", Path("refs/kth.txt").read_text()
        )
    }
    for task in tasks:
        if task == "IPN":
            d = subset(metadata(ipn), DENSE)

            def action(key, b):
                rows = d[d.key == key]
                with tempfile.NamedTemporaryFile(suffix=".avi", dir=OUT) as temp:
                    temp.write(b)
                    temp.flush()
                    encode(
                        temp.name,
                        [(r.number, r.a - 1, r.b - 1) for r in rows.itertuples()],
                        nets,
                        True,
                    )

            assert walk(ipn, action, DENSE) == set(d.key)
        else:
            _, _, _, ids, _ = datasets(task)
            j = 0
            for k in ["weizmann"] if task == "Weizmann" else ["d1", "d2", "d3", "d4"]:
                for row in ml[ml.task == k].itertuples():
                    file = Path("data") / k / Path(row.relative).name
                    assert checksum(file) == row.sha256
                    if k == "weizmann":
                        cap = cv2.VideoCapture(str(file))
                        lo, hi = 0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
                        cap.release()
                    else:
                        lo, hi = spans[file.stem]
                    if hi - lo + 1 >= 32:
                        encode(file, [(ids[j], lo, hi)], nets)
                    j += 1
                    if j % 100 == 0:
                        print(task, j, flush=True)
            assert j == len(ids)


def tabulate(ds, ipn):
    y, person, folds, ids, _ = datasets(ds, ipn)
    use = np.array([(OUT / (str(i) + ".npz")).is_file() for i in ids])
    if ds == "IPN":
        d = subset(metadata(ipn), DENSE)
        requested = np.isin(ids, d[d.n >= 32].number)
        assert use[requested].all()
        use = requested
    else:
        assert use.sum() == dict(KTH=593, Weizmann=93)[ds]
    y, person = y[use], person[use]
    rows = []
    for name in ("mobile", "resnet"):
        x = np.stack([np.load(OUT / (str(i) + ".npz"))[name] for i in ids[use]]).astype(float)
        base = x[:, :16]
        d, _ = means(base)
        for test in folds:
            te = test[use]
            s, h = train(d[~te], y[~te])
            for key, z in [("16", base), ("pair", np.repeat(base, 2, axis=1)), ("32", x[:, 16:])]:
                o, u = means(z)
                info = dict(dataset=ds, encoder=name, sampling=key, actor=person[te])
                for p, sc in [("frozen", s), ("updated", StandardScaler().fit(o[~te]))]:
                    for order, b in [("o", o), ("u", u)]:
                        info[p + "_" + order] = (h.predict(sc.transform(b[te])) == y[te]).astype(
                            float
                        )
                    info[p + "_loss"] = info[p + "_o"] - info[p + "_u"]
                info["delta_loss"] = info["updated_loss"] - info["frozen_loss"]
                rows.append(pd.DataFrame(info))
    out = []
    for (name, key), v in pd.concat(rows).groupby(["encoder", "sampling"]):
        a = v.drop(columns=["dataset", "encoder", "sampling"]).groupby("actor").mean()
        out.append(
            dict(
                dataset=ds,
                encoder=name,
                sampling=key,
                total=len(y),
                people=len(a),
                clips=len(v),
                **summarise(a),
            )
        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ipn", type=Path, default=Path("data"))
    p.add_argument("--encode", type=Path, metavar="WEIGHTS")
    p.add_argument("--out", type=Path, default=Path("tables"))
    p.add_argument("--datasets", nargs="+", default=["Weizmann", "KTH", "IPN"])
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    if a.encode:
        prep(a.datasets, a.ipn, init(a.encode)[0])
    with threadpool_limits(limits=1):
        df = pd.concat([tabulate(task, a.ipn) for task in a.datasets])
    df.to_csv(a.out / "sampling.csv", index=False)
    print(
        df[
            [
                "dataset",
                "encoder",
                "sampling",
                "total",
                "clips",
                "updated_loss",
                "frozen_loss",
                "delta_loss",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
