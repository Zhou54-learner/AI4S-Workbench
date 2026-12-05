"""Render presentation figures from archived numbers. No reference values enter the plots."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch
from common import ROOT, new_run

INK = "#172D42"
MUTED = "#425A6A"
TEAL = "#007F79"
BLUE = "#356B9B"
RUST = "#B95231"
PURPLE = "#705B92"
COL = [MUTED, BLUE, RUST, TEAL]
DP = LinearSegmentedColormap.from_list("balance", [BLUE, "#FBFAF6", RUST])
SEQ = LinearSegmentedColormap.from_list("weights", ["#F4F8F6", TEAL])
DP.set_bad("#E3E6E8")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": "#BAC8CE",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "mini-transformer",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    }
)


def fig(label, title, note):
    f = plt.figure(figsize=(12.4, 7.0), facecolor="white")
    f.text(0.055, 0.948, label, color=TEAL, weight="bold", fontsize=11)
    f.text(0.055, 0.872, title, fontsize=26, weight="bold")
    f.text(0.055, 0.045, note, fontsize=11, color=MUTED)
    return f


def export(f, out, name):
    for ext in ["svg", "pdf", "png"]:
        f.savefig(out / f"{name}.{ext}", dpi=300, facecolor="white")
        if ext == "svg":
            svg = out / f"{name}.svg"
            svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8",newline="\n")
    plt.close(f)


def heat(ax, data, title, xt, yt, limit=1, positive=False, fmt=".2f"):
    a = np.asarray(data, float)
    cm = SEQ if positive else DP
    norm = Normalize(0 if positive else -limit, limit)
    ax.imshow(np.ma.masked_invalid(a), cmap=cm, norm=norm, aspect="equal")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=15, pad=9)
    ax.set_xticks(range(len(xt)), xt, fontsize=10)
    ax.set_yticks(range(len(yt)), yt, fontsize=10)
    ax.tick_params(length=0, pad=4)
    for (i, j), v in np.ndenumerate(a):
        st = (
            "mask"
            if not np.isfinite(v)
            else (format(v, fmt) if abs(v) >= 0.5 * 10 ** (-int(fmt[1:-1])) else format(0, fmt))
        )
        color = "white" if np.isfinite(v) and abs(v) > limit * 0.64 else INK
        ax.text(j, i, st, ha="center", va="center", fontsize=9.5, color=color)
    for sp in ax.spines.values():
        sp.set_visible(False)


def bars(ax, series, labels, title):
    xx = np.arange(len(labels))
    w = 0.78 / len(series)
    for j, (name, y) in enumerate(series.items()):
        ax.bar(xx + (j - (len(series) - 1) / 2) * w, y, w * 0.95, label=name, color=COL[j])
    ax.set_ylim(0, 1)
    ax.set_xticks(xx, labels)
    ax.set_title(title, fontsize=16, loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def t0(root, out):
    data = json.loads((root / "states.json").read_text())
    states = data["states"]
    h = states["Initial"]
    grad = json.loads((root / "backward.json").read_text())
    tok = ["1", "2", "3", "4", "5"]
    feat = ["A", "B", "C", "op", "A′", "B′", "C′"]
    abc = list("ABC")
    f = fig(
        "T0   /   01     REPRESENTATION",
        "One input, three projections",
        "Rows 1–4 are records. Row 5 is the query; its three result features are zero. All entries are dimensionless.",
    )
    g = f.add_gridspec(
        2,
        4,
        left=0.055,
        right=0.96,
        top=0.78,
        bottom=0.15,
        wspace=0.5,
        hspace=0.42,
        width_ratios=[2.1, 1, 1, 1.2],
    )
    heat(f.add_subplot(g[:, 0]), data["X"], "Input  X", feat, tok, fmt=".0f")
    for j, key in enumerate("QKV"):
        cols = abc if key == "V" else ["1", "2"]
        heat(f.add_subplot(g[0, j + 1]), h["W" + key], f"Weights  $W_{key}$", cols, feat, fmt=".1f")
        heat(f.add_subplot(g[1, j + 1]), h[key], f"Projection  {key}", cols, tok, fmt=".1f")
    export(f, out, "01-projections")
    f = fig(
        "T0   /   02     ROUTING",
        "From association scores to attention",
        "Rows = queries; columns = keys. Only (5,5) is masked. Scores share a colour scale; weights are probabilities.",
    )
    g = f.add_gridspec(1, 3, left=0.06, right=0.97, top=0.76, bottom=0.18, wspace=0.25)
    for j, (k, t, l, pos) in enumerate(
        [
            ("S", "Raw score  S", 1.5, False),
            ("Z_masked", "Scaled + masked  Z", 1.5, False),
            ("A", "Attention  A", 1, True),
        ]
    ):
        heat(f.add_subplot(g[0, j]), h[k], t, tok, tok, l, pos)
    export(f, out, "02-routing")
    f = fig(
        "T0   /   03     VALUE READOUT",
        "How the query builds its three logits",
        "Each cell on the right equals a query weight times one Value component. Column sums form y₅, not class probabilities.",
    )
    g = f.add_gridspec(1, 2, left=0.09, right=0.93, top=0.73, bottom=0.19, wspace=0.30)
    ax = f.add_subplot(g[0, 0])
    y = h["A"][4]
    ax.barh(tok, y, color=[TEAL, BLUE, BLUE, BLUE, "#B6C6CD"])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.65)
    ax.set_xlabel("Attention weight")
    ax.set_ylabel("Token")
    ax.set_title("Query row 5", loc="left", weight="bold")
    for i, v in enumerate(y):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center")
    heat(
        f.add_subplot(g[0, 1]),
        h["contributions"],
        "Contribution by state",
        abc,
        tok,
        0.55,
        True,
        ".3f",
    )
    export(f, out, "03-aggregation")
    f = fig(
        "T0   /   04     REVERSE MODE",
        "One loss sends gradients along two paths",
        "Backward dependencies, not signal magnitudes. The score gradient is zero at (5,5); parameter gradients sum over shared uses of X.",
    )
    ax = f.add_axes([0.04, 0.14, 0.92, 0.65])
    ax.set(xlim=(0, 12.7), ylim=(0, 4.2))
    ax.axis("off")

    def node(x, y, w, text, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 0.34),
                w,
                0.68,
                boxstyle="round,pad=0.025,rounding_size=0.08",
                facecolor="white",
                edgecolor=color,
                lw=1.7,
            )
        )
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=14, color=color)
        return x, y, w

    def edge(a, b, color):
        ax.annotate(
            "",
            xy=(b[0] - 0.04, b[1]),
            xytext=(a[0] + a[2] + 0.04, a[1]),
            arrowprops=dict(
                arrowstyle="-|>", mutation_scale=13, lw=1.6, color=color, shrinkA=0, shrinkB=0
            ),
        )

    a = node(0.12, 2.15, 1.9, "p − target\n→ dY row 5", INK)
    v = node(3, 3.2, 2.1, "dV = Aᵀ dY", TEAL)
    w = node(6.15, 3.2, 2.5, "dWᵥ = Xᵀ dV", TEAL)
    edge(a, v, TEAL)
    edge(v, w, TEAL)
    at = node(2.68, 1.25, 1.9, "dA = dY Vᵀ", BLUE)
    z = node(5.02, 1.25, 1.75, "softmax\n→ dZ", BLUE)
    s = node(7.22, 1.25, 1.6, "dS = dZ/√2", BLUE)
    edge(a, at, BLUE)
    edge(at, z, BLUE)
    edge(z, s, BLUE)
    for yy, sub in [(1.95, "Q"), (0.55, "K")]:
        b = node(9.25, yy, 1.05, "d" + sub, BLUE)
        c = node(10.98, yy, 1.45, "dW" + sub, BLUE)
        edge(s, b, BLUE)
        edge(b, c, BLUE)
    ax.text(3, 3.82, "VALUE PATH", weight="bold", color=TEAL, fontsize=11)
    ax.text(2.68, 1.86, "ROUTING PATH", weight="bold", color=BLUE, fontsize=11)
    export(f, out, "04-backward-paths")
    f = fig(
        "T0   /   05     PARAMETER SENSITIVITY",
        "Gradients of the three shared matrices",
        "All 49 derivatives are shown on one signed colour scale. Rows correspond to the seven input features.",
    )
    g = f.add_gridspec(1, 3, left=0.10, right=0.90, top=0.76, bottom=0.15, wspace=0.5)
    lim = max(abs(np.array(grad["dW" + k])).max() for k in "QKV")
    for j, k in enumerate("QKV"):
        heat(
            f.add_subplot(g[0, j]),
            grad["dW" + k],
            "∂L / ∂W" + k,
            abc if k == "V" else ["1", "2"],
            feat,
            lim,
            fmt=".3f",
        )
    export(f, out, "05-gradients")
    f = fig(
        "T0   /   06     ONE SGD STEP",
        "Routing weights and class probabilities",
        "All four conditions start from the same parameters (η = 0.1). A Value-only update changes the readout without changing the routing.",
    )
    g = f.add_gridspec(1, 2, left=0.07, right=0.97, top=0.68, bottom=0.19, wspace=0.19)
    axes = [f.add_subplot(g[0, j]) for j in range(2)]
    bars(axes[0], {k: v["A"][4] for k, v in states.items()}, tok, "Query weights by token")
    bars(axes[1], {k: v["p"] for k, v in states.items()}, abc, "Probability by class")
    axes[0].set_ylabel("Weight / probability")
    f.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.96, 0.845),
    )
    export(f, out, "06-updates")
    f = fig(
        "T0   /   07     OBJECTIVE",
        "One-sample loss after one update",
        "Cross-entropy uses natural logarithms. A lower loss on this query does not test any unseen permutation rule.",
    )
    ax = f.add_axes([0.11, 0.20, 0.80, 0.54])
    vals = [v["loss"] for v in states.values()]
    b = ax.bar(list(states), vals, width=0.57, color=COL)
    ax.bar_label(b, fmt="%.4f", padding=5, fontsize=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Cross-entropy (nats)")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    export(f, out, "07-loss")


def comparison(root, out):
    with (root / "metrics.csv").open() as fp:
        data = list(csv.DictReader(fp))
    f = fig(
        "E03   /   08     HELD-OUT RULES",
        "Performance as the query gets longer",
        "Shared test rules; seed means. Shading: longer than training. Dotted: uniform token reference (1/5).",
    )
    g = f.add_gridspec(1, 2, left=0.085, right=0.96, top=0.69, bottom=0.19, wspace=0.24)
    for j, mode in enumerate(["tf", "ar"]):
        ax = f.add_subplot(g[0, j])
        ax.axvspan(6.5, 12.4, color="#EEF3F4")
        ax.axhline(0.2, ls=":", color=MUTED, lw=1.5)
        for key, lab, co, mark in [
            ("token_acc", "Token", TEAL, "o"),
            ("final_acc", "Final", BLUE, "s"),
            ("sequence_acc", "Sequence", RUST, "^"),
        ]:
            xs = sorted(
                {
                    int(r["length"])
                    for r in data
                    if r["kind"] == "transformer" and r["mode"] == mode and r["length"] != "all"
                }
            )
            ys = [
                np.mean(
                    [
                        float(r[key])
                        for r in data
                        if r["kind"] == "transformer"
                        and r["mode"] == mode
                        and r["length"] == str(l)
                    ]
                )
                for l in xs
            ]
            ax.plot(xs, ys, marker=mark, color=co, label=lab, lw=2)
        ax.set(
            xlim=(1.6, 12.4),
            ylim=(0, min(1.02, max(0.35, 1.12 * max(max(line.get_ydata()) for line in ax.lines)))),
            xticks=[2, 4, 6, 8, 10, 12],
            xlabel="Number of operations",
        )
        ax.set_title(["Teacher forcing", "Free autoregression"][j], weight="bold", loc="left")
        ax.grid(axis="y", alpha=0.16)
        if not j:
            ax.set_ylabel("Accuracy")
            f.legend(
                *ax.get_legend_handles_labels(),
                loc="upper right",
                ncol=3,
                bbox_to_anchor=(0.96, 0.84),
                frameon=False,
            )
    export(f, out, "08-length")


def counterfactuals(root, out):
    with (root / "seed-summary.csv").open() as fp:
        data = list(csv.DictReader(fp))
    f = fig(
        "T3   /   09     PAIRED INTERVENTIONS",
        "Changing a prediction is not enough",
        "Every pair has different oracle final states. Bars show seed means; both ends must be right to count as correct.",
    )
    grid = f.add_gridspec(1, 2, left=0.085, right=0.96, top=0.69, bottom=0.22, wspace=0.26)
    for j, (cohort, candidates) in enumerate(
        [
            (
                "context",
                [
                    ("b", "single", "T1 single"),
                    ("b", "multi", "T1 multi"),
                    ("seq", "transformer", "T2"),
                ],
            ),
            (
                "order",
                [
                    ("seq", "transformer", "T2"),
                    ("seq", "final-pe", "Final + PE"),
                    ("seq", "final-set", "Final set"),
                ],
            ),
        ]
    ):
        ax = f.add_subplot(grid[0, j])
        xs = np.arange(len(candidates))
        w = 0.32
        for h, (key, lab, color) in enumerate(
            [
                ("pred_changed", "Prediction changed", MUTED),
                ("both_final_correct", "Both correct", TEAL),
            ]
        ):
            ys = [
                float(
                    next(
                        r["mean"]
                        for r in data
                        if (r["task"], r["kind"], r["cohort"], r["metric"]) == (t, k, cohort, key)
                    )
                )
                for t, k, _ in candidates
            ]
            ax.bar(xs + (h - 0.5) * w, ys, w, label=lab, color=color)
        ax.set(xticks=xs, xticklabels=[v[2] for v in candidates], ylim=(0, 1.06))
        ax.set_title(
            ["E01  |  Same query, new rules", "E02  |  Same rules, swapped operations"][j],
            loc="left",
            weight="bold",
            fontsize=13,
        )
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        if j == 0:
            ax.set_ylabel("Fraction of eligible pairs")
            f.legend(
                *ax.get_legend_handles_labels(),
                ncol=2,
                frameon=False,
                bbox_to_anchor=(0.96, 0.84),
                loc="upper right",
            )
    export(f, out, "09-paired")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--t0", type=Path, default=ROOT / "results/t0")
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    out = new_run("figures")
    t0(args.t0, out)
    if args.archive:
        comparison(args.archive, out)
        counterfactuals(args.archive, out)
    print(out)
