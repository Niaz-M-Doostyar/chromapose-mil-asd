"""Cross-check the v2 result tables without images, fitted models or participant records."""

from pathlib import Path
import numpy as np
import pandas as pd
from selection import PRIMARY, DENSE

T = Path("tables")


def read(k):
    t = pd.read_csv(T / (k + ".csv"))
    assert not t.empty
    return t


def check():
    z = read("scaling")
    assert z.shape[0] == 48
    assert z.groupby(["dataset", "encoder", "r"]).size().eq(1).all()
    tol = 1e-9

    def close(a, b):
        np.testing.assert_allclose(a, b, atol=tol, rtol=0)

    for t in [z, read("input_scaling"), read("sampling")]:
        for p in ["updated", "frozen"]:
            close(t[p + "_loss"], t[p + "_o"] - t[p + "_u"])
            if p + "_draw_loss" in t:
                close(t[p + "_draw_loss"], t[p + "_o"] - t[p + "_sampled"])
        close(t.delta_loss, t.updated_loss - t.frozen_loss)
        for k in t:
            if k.endswith("_lo"):
                assert (t[k] <= t[k[:-3] + "_hi"]).all()
    base = z[z.r == 1]
    close(base.delta_loss, 0)
    close(base.delta_draw_loss, 0)
    close(z.groupby(["dataset", "encoder"]).updated_o.std(), 0)
    g = z.query('dataset in ["KTH","Weizmann"] and encoder!="token" and r==8')
    assert (g.updated_draw_loss > 0).all() and (g.frozen_draw_loss < 0).all()
    assert (g.positive == 9).all()
    close(g[g.dataset == "KTH"].sort_values("encoder").delta_loss, [207 / 216, 183 / 216])
    cross = read("crossings")
    assert cross.errors.sum() == 0
    orig = cross.query('dataset in ["KTH","Weizmann"] and encoder!="token"')
    assert orig.n.sum() == 7416 and orig.ties.sum() == 0
    close(orig.query('policy=="updated" and order=="o"').switched.sum(), 0)
    a = read("input_orders")
    close(a.gain, a.UU - a.OU)
    close(a.loss, a.OO - a.OU)
    assert a.shape[0] == 12
    n = read("cohort")
    assert n.query('cohort=="analysed"').videos.sum() == sum(PRIMARY) - 1
    assert n.query('cohort=="sampling"').videos.sum() <= sum(DENSE)
    clips = int(n.query('cohort=="analysed" and split=="test"').clips.iloc[0])
    assert set(a[a.dataset == "IPN"].clips) == {clips}
    confusion = read("ipn_confusion")
    for (name, k), m in confusion.groupby(["encoder", "condition"]):
        q = m[["up", "down", "left", "right"]].to_numpy()
        assert q.shape == (4, 4) and q.sum() == clips * m.draws.iloc[0]
        assert m.draws.nunique() == 1 and np.array_equal(m.actual.values, np.arange(4))
        if n.query('cohort=="analysed" and split=="test"').people.iloc[0] * 16 == clips and k in [
            "OO",
            "OU",
            "UO",
            "UU",
        ]:
            close(q.trace() / q.sum(), a.query('dataset=="IPN" and encoder==@name')[k].iloc[0])
    si = read("input_scaling").query("r==1").set_index("dataset")
    for code, k in [("OO", "updated_o"), ("OU", "updated_u")]:
        close(si[k], a[a.encoder == "swin"].set_index("dataset").loc[si.index, code])
    assert read("davis_pixel_control").iloc[-1].correct == 59
    assert read("partition_sensitivity").same_matrix.sum() == 1
    assert read("video_audit").transformer_switched.sum() == 6
    print(
        "PASS. Both scaling policies, bounds, crossings, matched input evaluations and exclusions checked."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    check()
