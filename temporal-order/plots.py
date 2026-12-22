"""All publication graphic panels use aggregate data or constructed sequences only."""

from pathlib import Path
import numpy as np, pandas as pd, sys, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb

navy = "#193851"
teal = "#007568"
red = "#b94b19"
gray = "#65798b"
blue = "#4069a2"
grid = "#d9e2e9"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.labelcolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "text.color": navy,
        "font.size": 9.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": grid,
        "grid.color": grid,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.titleweight": "bold",
        "axes.titlecolor": navy,
        "axes.titlesize": 10.8,
        "pdf.fonttype": 42,
    }
)
dest = Path("figures")
dest.mkdir(exist_ok=True)


def save(fig, i):
    for ext in ["png", "pdf"]:
        fig.savefig(dest / f"figure{i}.{ext}", dpi=350, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def title(a, t):
    a.set_title(t, loc="left", pad=9)


def read(ds, what="scores"):
    f = pd.read_csv("tables/" + ds + "_" + what + ".csv")
    return f[f.C == 0.01]


palette = [navy, red, blue, teal]
keys = ["Ordered", "Fixed", "Centred", "Refit"]
names = {"mobile": "MobileNetV3", "resnet": "ResNet18", "video": "R(2+1)D"}


def synthetic():
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 3.6), gridspec_kw={"height_ratios": [1.15, 1]})
    synth = json.load(open("clinical/synthetic.json"))
    rows = []
    for i, (name, ttl) in enumerate(
        zip(["amplitude", "order"], ["Amplitude carries the label", "Order carries the label"])
    ):
        a = ax[0, i]
        title(a, "ab"[i] + "   " + ttl)
        for j in range(2):
            r = 8 if not i else 8 * (1 + j)
            h = (1 + j) if not i else 1
            t = np.repeat(np.arange(r) % 2, 96 // r)
            y = h * t + 3.1 * j
            rows.extend([[name, j, q + 1, int(v)] for q, v in enumerate(h * t)])
            a.step(np.arange(97), np.r_[y, y[-1]], where="post", lw=1.55, color=[navy, teal][j])
        a.set(
            yticks=[0.5, 3.9],
            yticklabels=["Class 0", "Class 1"],
            xlim=(-1, 97),
            ylim=(-0.4, 5.55),
            xticks=[0, 24, 48, 72, 96],
            xlabel="Sequence position",
        )
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
        b = ax[1, i]
        p = np.array(synth[name]) * 100
        b.barh(np.arange(4), p, color=palette, height=0.56)
        for k, v in enumerate(p):
            b.text(v + 2, k, f"{v:g}%", va="center", fontsize=9)
        b.set(xlim=(0, 123), yticks=np.arange(4), yticklabels=keys, xticks=[0, 50, 100])
        b.invert_yaxis()
        b.tick_params(length=0)
        b.spines["bottom"].set_visible(False)
        b.axvline(50, color=gray, lw=0.7, ls=":", zorder=0)
    fig.subplots_adjust(wspace=0.40, hspace=0.60)
    save(fig, 1)
    pd.DataFrame(rows, columns="task label position level".split()).to_csv(
        "tables/synthetic_input.csv", index=False
    )


def intervals():
    z = pd.read_csv("tables/comparisons.csv")
    z = z[z.C == 0.01]
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.7), sharey=True)
    for j, (ax, ds) in enumerate(zip(axes, ["Weizmann", "KTH"])):
        title(ax, "ab"[j] + "   " + ds)
        for i, k in enumerate(names):
            for h, key in enumerate(["fixed_loss", "refit_loss"]):
                row = z[(z.dataset == ds) & (z.encoder == k) & (z.comparison == key)].iloc[0]
                y = i + (h - 0.5) * 0.27
                col = [red, teal][h]
                ax.plot([row.lower * 100, row.upper * 100], [y, y], color=col, lw=1.8)
                ax.scatter(
                    row.estimate * 100,
                    y,
                    color=col,
                    s=38,
                    marker=["o", "s"][h],
                    zorder=4,
                    edgecolors="white",
                    linewidths=0.6,
                )
                ax.text(
                    0.97,
                    y,
                    f"{row.estimate*100:+.1f}",
                    color=col,
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=9,
                )
            if i < 2:
                ax.axhline(i + 0.5, color=grid, lw=0.7)
        ax.axvline(0, color=navy, ls=":", lw=1.1)
        ax.set(yticks=[0, 1, 2], yticklabels=list(names.values()), ylim=(2.48, -0.48))
        d = z[
            (z.dataset.isin(["Weizmann", "KTH"])) & z.comparison.isin(["fixed_loss", "refit_loss"])
        ]
        lo = np.floor(d.lower.min() * 10) * 10
        hi = np.ceil(d.upper.max() * 10) * 10
        ax.set(xlim=(lo, hi + 18), xticks=np.arange(lo, hi + 1, 20))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.subplots_adjust(wspace=0.14, bottom=0.23)
    fig.text(0.51, 0.095, "Loss from ordered accuracy (percentage points)", ha="center")
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=w, label=l)
            for c, w, l in [(red, "o", "Fixed rule"), (teal, "s", "Refitted rule")]
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.52, -0.05),
        frameon=False,
    )
    save(fig, 2)


def repeated():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.1), sharey=True)
    for i, ds in enumerate(["Weizmann", "KTH"]):
        tab = read(ds)
        for j, k in enumerate(["mobile", "resnet"]):
            ax = axes[i, j]
            title(ax, "abcd"[i * 2 + j] + "   " + ds + "  ·  " + names[k])
            s = tab[tab.encoder == k].set_index("method").estimate
            for t, (l, c, m, ls) in enumerate(
                [
                    ("Ordered", navy, "D", "-"),
                    ("Fixed", red, "o", "-"),
                    ("Scaled", blue, "s", "--"),
                    ("Refit", teal, "^", ":"),
                ]
            ):
                v = (
                    s.loc[["Fixed", "Fixed x2", "Fixed x4", "Fixed x8"]].to_numpy()
                    if l == "Fixed"
                    else np.repeat(s[l], 4)
                )
                ax.plot(
                    range(4),
                    100 * v,
                    lw=1.7,
                    color=c,
                    marker=m,
                    ls=ls,
                    ms=5,
                    label=l,
                    markeredgecolor="white",
                    markeredgewidth=0.55,
                )
            ax.set(
                xticks=range(4),
                xticklabels=["1", "2", "4", "8"],
                yticks=[0, 25, 50, 75, 100],
                ylim=(-3, 103),
            )
            ax.grid(axis="y")
            if not j:
                ax.set_ylabel("Actor accuracy (%)")
            if i:
                ax.set_xlabel("Copies per frame")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.055),
        frameon=False,
    )
    fig.subplots_adjust(hspace=0.45, wspace=0.16, bottom=0.18)
    save(fig, 3)


def pair():
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.1, 4.05), gridspec_kw={"height_ratios": [1, 1.7]})
    title(a, "a   Two labels for the same 16 frames")
    idx = np.column_stack([np.arange(8), np.arange(8, 16)]).ravel()
    rows = []
    for j, z in enumerate([np.arange(16), idx]):
        for xi, k in enumerate(z):
            a.add_patch(Rectangle((xi + 0.02, j + 0.03), 0.95, 0.91, fc=navy if k < 8 else teal))
            a.text(
                xi + 0.5, j + 0.5, str(k + 1), ha="center", va="center", color="white", fontsize=9
            )
            rows.append([j, xi + 1, k + 1])
    a.set(
        yticks=[0.5, 1.5],
        yticklabels=["Recorded", "Interleaved"],
        xticks=[],
        xlim=(0, 16),
        ylim=(2, 0),
    )
    a.spines[["left", "bottom"]].set_visible(False)
    a.tick_params(length=0)
    title(b, "b   Accuracy on 30 held-out DAVIS scenes")
    z = read("DAVIS")
    for j, (k, lab) in enumerate(names.items()):
        s = z[z.encoder == k].set_index("method").estimate
        for i, (name, col) in enumerate([("Ordered", navy), ("Sampled", red), ("Refit", teal)]):
            v = s[name] * 100
            b.bar(j + (i - 1) * 0.22, v, 0.2, color=col, label=name if not j else None)
            b.text(
                j + (i - 1) * 0.22,
                v + 2,
                f"{v:.1f}".removesuffix(".0"),
                color=col,
                ha="center",
                va="bottom",
                fontsize=8.6,
            )
    b.set(
        xticks=range(3),
        xticklabels=list(names.values()),
        ylabel="Accuracy (%)",
        ylim=(0, 120),
        yticks=[0, 25, 50, 75, 100],
    )
    b.axhline(50, color=gray, ls=":", lw=1, zorder=0)
    b.grid(axis="y")
    b.legend(
        handles=b.get_legend_handles_labels()[0],
        labels=["Recorded", "Random order", "Refitted"],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.47),
        frameon=False,
    )
    fig.subplots_adjust(hspace=0.50, bottom=0.20)
    save(fig, 4)
    pd.DataFrame(rows, columns="label position frame".split()).to_csv(
        "tables/interleave.csv", index=False
    )


def clinical():
    d = pd.read_csv("clinical/decisions.csv")
    d = d[(d.feature == "VGG") & (d.method == "Centred")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for j, ax in enumerate(axs):
        title(ax, "ab"[j] + "   " + ["Typical development", "Autism spectrum disorder"][j])
        z = d[d.label == j].pivot(
            index="ordered_prediction", columns="comparison_prediction", values="count"
        )
        for a in range(2):
            for b in range(2):
                c = navy if a == b else "#f7e7db"
                ax.add_patch(Rectangle((b + 0.01, a + 0.01), 0.98, 0.98, fc=c))
                ax.text(
                    b + 0.5,
                    a + 0.5,
                    str(z.loc[a, b]),
                    ha="center",
                    va="center",
                    color="white" if a == b else "#863714",
                    fontsize=18,
                    weight="bold",
                )
        ax.set(
            xticks=[0.5, 1.5],
            xticklabels=["Negative", "Positive"],
            yticks=[0.5, 1.5],
            yticklabels=["Negative", "Positive"],
            xlim=(0, 2),
            ylim=(2, 0),
            xlabel="After centring",
        )
        ax.tick_params(length=0)
        ax.spines[["left", "bottom"]].set_visible(False)
    axs[0].set_ylabel("Original decision")
    fig.subplots_adjust(wspace=0.44)
    save(fig, 5)


if __name__ == "__main__":
    Path("tables").mkdir(exist_ok=True)
    if Path("clinical/synthetic.json").is_file():
        synthetic()
    if Path("tables/DAVIS_scores.csv").is_file():
        pair()
    if Path("clinical/decisions.csv").is_file():
        clinical()
    if Path("tables/comparisons.csv").is_file():
        intervals()
        repeated()
    if not any(dest.glob("figure*.pdf")):
        raise SystemExit("Run the benchmark or developmental workflow first.")
