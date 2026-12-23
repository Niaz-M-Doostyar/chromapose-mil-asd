"""Five figures for version 3. Run in a directory with the aggregate tables."""

from pathlib import Path
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import argparse

INK = "#192F45"
TEAL = "#006F68"
ORANGE = "#B74313"
GREY = "#596C7A"
GRID = "#DBE3E9"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.4,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.edgecolor": GREY,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def read(key):
    return pd.read_csv(T / (key + ".csv"))


def heading(ax, letter, text):
    ax.set_title(text, loc="left", pad=9, fontsize=10.3, fontweight="bold")
    ax.text(-0.15, 1.065, letter, transform=ax.transAxes, fontsize=12.5, weight="bold")


def tidy(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.65, zorder=0)
    ax.set_axisbelow(True)


def save(f, i):
    for fmt in ["pdf", "png"]:
        f.savefig(
            OUT / f"figure{i}.{fmt}",
            dpi=320,
            facecolor="white",
            metadata={"Creator": "scaling_figures.py"},
        )
    plt.close(f)


def key(f, labels, ncol=2, where=0.0):
    handles = [
        Line2D(
            [0],
            [0],
            color=c,
            marker=m,
            ls=ls,
            ms=5,
            lw=1.6,
            markerfacecolor=c if m != "o" else "white",
            markeredgewidth=1.5,
            label=t,
        )
        for t, c, m, ls in labels
    ]
    f.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, where),
        frameon=False,
        ncol=ncol,
        handlelength=2.15,
        columnspacing=1.8,
        fontsize=9.2,
    )


def fig1():
    data = read("scaling").query('encoder=="mobile"')
    f, axs = plt.subplots(2, 3, figsize=(7.25, 4.85))
    f.subplots_adjust(top=0.902, left=0.099, right=0.978, bottom=0.16, wspace=0.32, hspace=0.57)
    for i, ds in enumerate(["KTH", "Weizmann"]):
        g = data[data.dataset == ds].sort_values("r")
        for j, (label, v) in enumerate(
            [("Ordered", "o"), ("At mean score", "u"), ("Loss (points)", "loss")]
        ):
            ax = axs[i, j]
            tidy(ax)
            heading(ax, "abcdef"[3 * i + j], label)
            if j < 2:
                ax.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
            else:
                ax.set(ylim=(-55, 80), yticks=[-40, 0, 40, 80])
                ax.axhline(0, color=GREY, lw=1)
            if j == 0:
                ax.set_ylabel(ds + " (%)", labelpad=3, weight="bold")
            for k, c, ls, mark in [("updated", TEAL, "-", "o"), ("frozen", ORANGE, "--", "s")]:
                ax.plot(
                    np.arange(4),
                    100 * g[k + "_" + v],
                    color=c,
                    lw=2,
                    ls=ls,
                    marker=mark,
                    markersize=5,
                    mew=1.4,
                    mfc="white" if mark == "o" else c,
                )
            ax.set_xticks(range(4), [1, 2, 4, 8])
            ax.set_xlim(-0.18, 3.18)
            if i == 1:
                ax.set_xlabel("Copies per frame", labelpad=1)
    key(
        f,
        [("Updated scaler", TEAL, "o", "-"), ("Frozen scaler", ORANGE, "s", "--")],
        where=-0.003,
    )
    save(f, 1)


def fig2():
    f, (ax, bx) = plt.subplots(
        1, 2, figsize=(7.25, 2.86), gridspec_kw={"width_ratios": [1, 1.28]}
    )
    f.subplots_adjust(left=0.143, right=0.973, top=0.83, bottom=0.305, wspace=0.37)
    g = (
        read("crossings")
        .query('r==8 and encoder!="token" and dataset in ["KTH","Weizmann"]')
        .groupby(["policy", "order"])
        .sum(numeric_only=True)
    )
    heading(ax, "a", "Changed class (%)")
    tidy(ax, "x")
    for j, k in enumerate(["updated", "frozen"]):
        v = g.loc[k]
        yy = np.array([1, 0]) + 0.155 * (1 - 2 * j)
        x = (100 * v.switched / v.n).to_numpy()
        ax.barh(yy, x, 0.26, color=[TEAL, ORANGE][j])
        for u, z in zip(yy, x):
            ax.text(z + 1.3, u, f"{z:.1f}", va="center", fontsize=8.55)
    ax.set(
        xlim=(0, 102),
        yticks=[0, 1],
        yticklabels=["At mean", "Ordered"],
        xticks=[0, 25, 50, 75, 100],
        ylim=(-0.48, 1.5),
    )
    heading(bx, "b", "Signed loss (points)")
    tidy(bx, "x")
    bx.axvline(0, lw=1, color=GREY)
    g = (
        read("scaling")
        .query('r==8 and encoder!="token" and dataset in ["KTH","Weizmann"]')
        .sort_values(["dataset", "encoder"])
    )
    for i, k in enumerate(["updated", "frozen"]):
        c = [TEAL, ORANGE][i]
        bx.plot(
            100 * g[k + "_loss"],
            np.arange(4)[::-1] + 0.12,
            "o",
            ms=5.7,
            mew=1.5,
            mfc="white",
            color=c,
        )
        bx.plot(
            100 * g[k + "_draw_loss"], np.arange(4)[::-1] - 0.12, "x", ms=5.7, mew=1.6, color=c
        )
    bx.set(
        xlim=(-57, 80),
        xticks=[-50, -25, 0, 25, 50, 75],
        yticks=[3, 2, 1, 0],
        yticklabels=["K · M", "K · R", "W · M", "W · R"],
        ylim=(-0.46, 3.46),
    )
    key(
        f,
        [
            ("Updated", TEAL, "s", ""),
            ("Frozen", ORANGE, "s", ""),
            ("At mean score", INK, "o", ""),
            ("Mean accuracy", INK, "x", ""),
        ],
        4,
        0.024,
    )
    save(f, 2)


def fig3():
    f, axes = plt.subplots(1,2,figsize=(7.55,2.88),sharey=True)
    f.subplots_adjust(left=.116,right=.986,top=.81,bottom=.32,wspace=.10)
    frames=read('scaling').query("dataset=='IPN' and encoder=='mobile' and r==8").iloc[0]
    raw=read('input_scaling').query("dataset=='IPN' and r==2").iloc[0]
    extra=read('refit_bootstrap').set_index('encoder')
    for i,(ax,v,enc,title) in enumerate(zip(axes,[frames,raw],['mobile','swin'],
                 ['MobileNetV3 · eight copies','Video Swin · two copies'])):
        ax.set_title(title,loc='left',pad=10,fontsize=10.4,fontweight='bold')
        ax.text(-.092,1.08,'ab'[i],transform=ax.transAxes,fontsize=12,weight='bold')
        ax.axvline(0,color=GREY,lw=1.1,zorder=1)
        ax.axhline(.5,color=GRID,lw=.8,zorder=0)
        ax.set_xlim(-33,53)
        ax.set_ylim(-.48,2.48)
        ax.set_yticks([2,1,0],['Updated','Frozen','Contrast'])
        ax.set_xticks([-30,-15,0,15,30,45],['−30','−15','0','15','30','45'])
        ax.tick_params(axis='y',length=0,pad=5)
        for k,post,y in [('updated_loss','updated',2),('frozen_loss','frozen',1),('delta_loss','contrast',0)]:
            x=v[k]*100
            np.testing.assert_allclose(x,100*extra.loc[enc,post])
            for offset,tab,col,marker,field in [(.115,v,TEAL,'o',k),(-.115,extra.loc[enc],ORANGE,'s',post)]:
                lo=100*tab[field+'_lo']
                hi=100*tab[field+'_hi']
                ax.errorbar(x,y+offset,xerr=[[x-lo],[hi-x]],color=col,fmt=marker,
                            ms=5,mfc='white' if marker=='o' else col,mew=1.35,
                            lw=1.5,capsize=2.1,zorder=3)
        tidy(ax,'x')
        ax.spines['left'].set_visible(False)
    f.text(.55,.146,'Ordered advantage or difference between policies (percentage points)',
           ha='center',fontsize=9.25)
    key(f,[('Test participants only',TEAL,'o','-'),('Training and test participants',ORANGE,'s','-')],where=-.012)
    save(f,3)


def fig4():
    s = read("scaling").query('r==2 and encoder=="token"')
    t = read("input_scaling").query("r==2")
    f, axes = plt.subplots(1, 2, figsize=(7.25, 3.18))
    f.subplots_adjust(top=0.838, bottom=0.234, left=0.131, right=0.977, wspace=0.41)
    labels = ["Weizmann", "KTH", "IPN"]
    for j, (ax, data, title) in enumerate(
        zip(axes, [s, t], ["After Swin encoding", "Before Swin encoding"])
    ):
        heading(ax, "ab"[j], title)
        g = data.set_index("dataset").loc[labels]
        tag = "_loss"
        ax.axvline(0, color=GREY, lw=1)
        tidy(ax, "x")
        for i, (p, col, sym) in enumerate([("updated", TEAL, "o"), ("frozen", ORANGE, "s")]):
            k = p + tag
            e = 100 * g[k]
            ax.errorbar(
                e,
                np.array([2, 1, 0]) + 0.135 * (1 - 2 * i),
                xerr=[e - 100 * g[k + "_lo"], 100 * g[k + "_hi"] - e],
                fmt=sym,
                color=col,
                lw=1.45,
                capsize=2.6,
                ms=5,
                mew=1.4,
                mfc="white" if i == 0 else col,
            )
        ax.set(ylim=(-0.52, 2.52), yticks=[0, 1, 2], yticklabels=labels[::-1])
        ax.set_xlabel("Signed loss (points)")
    extent = max(
        20,
        int(
            np.ceil(
                max(
                    data[[p + "_loss_" + q for p in ["updated", "frozen"] for q in ["lo", "hi"]]]
                    .abs()
                    .max()
                    .max()
                    for data in [s, t]
                )
                * 5
            )
            * 20
        ),
    )
    for ax in axes:
        ax.set_xlim(-extent * 1.03, extent * 1.03)
        ax.set_xticks(np.linspace(-extent, extent, 5))
    key(
        f, [("Updated scaler", TEAL, "o", "-"), ("Frozen scaler", ORANGE, "s", "-")], where=-0.011
    )
    save(f, 4)


def fig5():
    d = read("sampling")
    f, axes = plt.subplots(1, 2, figsize=(7.25, 3.16))
    f.subplots_adjust(top=0.84, bottom=0.24, left=0.131, right=0.97, wspace=0.40)
    labels = ["Weizmann", "KTH", "IPN"]
    for j, (ax, enc, txt) in enumerate(
        zip(axes, ["mobile", "resnet"], ["MobileNetV3", "ResNet18"])
    ):
        heading(ax, "ab"[j], txt)
        ax.axvline(0, color=GREY, lw=1)
        tidy(ax, "x")
        for i, (q, col, sym) in enumerate([("pair", INK, "s"), ("32", TEAL, "o")]):
            g = (
                d[(d.encoder == enc) & (d.sampling.astype(str) == q)]
                .set_index("dataset")
                .loc[labels]
            )
            x = 100 * g.delta_loss
            ax.errorbar(
                x,
                np.array([2, 1, 0]) + 0.135 * (1 - 2 * i),
                xerr=[x - 100 * g.delta_loss_lo, 100 * g.delta_loss_hi - x],
                fmt=sym,
                color=col,
                lw=1.4,
                capsize=2.6,
                ms=5,
                mew=1.4,
                mfc="white" if i else col,
            )
        ax.set(ylim=(-0.52, 2.52), yticks=[0, 1, 2], yticklabels=labels[::-1])
        ax.set_xlabel("Difference in losses (points)")
    lo = 20 * np.floor(5 * d.delta_loss_lo.min())
    hi = 20 * np.ceil(5 * d.delta_loss_hi.max())
    for ax in axes:
        ax.set_xlim(lo - 4, hi + 4)
    key(
        f,
        [("16 frames in pairs", INK, "s", "-"), ("32 sampled frames", TEAL, "o", "-")],
        where=-0.011,
    )
    save(f, 5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, default=Path("tables"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--figures", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    T = a.tables
    OUT = a.out
    OUT.mkdir(exist_ok=True)
    for i in a.figures:
        [fig1, fig2, fig3, fig4, fig5][i - 1]()
