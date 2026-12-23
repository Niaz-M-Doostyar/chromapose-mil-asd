"""Sensitivity on DAVIS scenes with a listed parent source. No scene keys leave memory."""

import argparse, re, zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import numpy as np, pandas as pd, cv2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits
from encode import checksum


def source(u):
    p = urlparse(u)
    if "youtube" in p.netloc:
        return parse_qs(p.query)["v"][0]
    if p.netloc == "youtu.be":
        return p.path[1:]
    return p.netloc + p.path.rstrip("/")


def test(file):
    assert checksum(file) == "e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492"
    d = np.load("private/davis.npz")
    m = d["meta"]
    with zipfile.ZipFile(file) as z:
        u = {
            k: source(v)
            for k, v in re.findall(
                r"\*\s+(\S+)\s+\[Link\]\((\S+)\)", z.read("DAVIS/SOURCES.md").decode()
            )
        }
        subset = np.isin(m[:, 0], list(u))
        x = d["video"][subset].astype(float)
        a = m[subset]
        assert len(set(u[k] for k in a[:, 0])) == len(a)
        assert len(set(a[:, 6])) == len(a)
        val = a[:, 1] == "val"
        assert len(a) == 44 and val.sum() == 15
        pix = []
        order = np.arange(16).reshape(2, 8).T.ravel()
        for k, _, _, _, _, lo, _ in a[val]:
            frames = sorted(
                p
                for p in z.namelist()
                if p.startswith("DAVIS/JPEGImages/480p/" + k + "/") and p.endswith(".jpg")
            )
            v = np.stack(
                [
                    cv2.resize(
                        cv2.imdecode(np.frombuffer(z.read(f), np.uint8), 1),
                        (64, 64),
                        interpolation=cv2.INTER_AREA,
                    ).reshape(-1)
                    for f in frames[int(lo) : int(lo) + 16]
                ]
            ).astype(float)
            g = pdist(v, metric="cityblock").mean() / v.shape[1]
            pix.append(
                [
                    np.abs(np.diff(v, axis=0)).mean() < g,
                    np.abs(np.diff(v[order], axis=0)).mean() >= g,
                ]
            )
    y = np.tile([0, 1], len(a))
    q = x[:, [0, 7], :].reshape(len(y), -1)
    te = val.repeat(2)
    sc = StandardScaler().fit(q[~te])
    clf = LogisticRegression(C=0.01, tol=1e-10, max_iter=3000, class_weight="balanced").fit(
        sc.transform(q[~te]), y[~te]
    )
    pred = clf.predict(sc.transform(q[te]))
    return pd.DataFrame(
        [
            dict(
                fit=(~val).sum(),
                test=val.sum(),
                paired=len(pred),
                video_correct=int((pred == y[te]).sum()),
                pixel_correct=int(np.sum(pix)),
            )
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("davis", type=Path)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        res = test(a.davis)
    print(res)
    res.to_csv("tables/listed_sources.csv", index=False)
