"""Redraw four evidence figures, without training and without overwriting the archive."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from data_phase2 import HERE, new_run
from curate import table
from plot import fig, export, TEAL, BLUE, RUST, MUTED


def charts(root, out):
    h = table(root / "history.csv")
    s = table(root / "scores.csv")

    def metric(**filters):
        a = [r for r in s if all(r[k] == str(v) for k, v in filters.items())]
        assert len(a) == 1, filters
        return a[0]

    f = fig(
        "PHASE 02   /   01     CONTROLLED PREFIXES",
        "The same model learns shorter tasks sooner",
        "Seed 17; identical rule sets, episode order and batch indices. Shorter prefixes provide fewer supervised tokens per update.",
    )
    g = f.add_gridspec(1, 2, left=0.085, right=0.96, bottom=0.20, top=0.72, wspace=0.27)
    ax, bx = [f.add_subplot(g[0, j]) for j in range(2)]
    for i, (kind, label, col) in enumerate(
        [("l1", "L = 1", BLUE), ("l2", "L = 2", TEAL), ("mixed", "L = 2–6", RUST)]
    ):
        a = [
            r
            for r in h
            if r["condition"] == kind and r["kind"] == "transformer" and r["seed"] == "17"
        ]
        xs = [int(v["update"]) for v in a]
        ax.plot(xs, [float(v["val_ce"]) for v in a], color=col, label=label, lw=2)
        ax.plot(xs, [float(v["train_ce"]) for v in a], color=col, ls=":", lw=1, alpha=0.75)
        xs = [180, 900, 3000]
        ys = [
            float(
                metric(
                    split="validation",
                    kind="transformer",
                    condition=kind,
                    seed=17,
                    update=u,
                    cohort="val",
                    mode="ar",
                    step="all",
                )["exact"]
            )
            for u in xs
        ]
        bx.plot(xs, ys, marker=["o", "s", "^"][i], color=col, label=label, lw=2)
    ax.set(yscale="log", xlabel="Optimizer updates", ylabel="Token cross-entropy (nats)")
    bx.set(
        xlabel="Optimizer updates",
        ylabel="Exact sequence accuracy",
        ylim=(-0.02, 1.06),
        xticks=[180, 900, 3000],
    )
    ax.set_title(
        "Loss: validation (solid), training (dotted)", loc="left", weight="bold", fontsize=13
    )
    bx.set_title("Validation: free autoregression", loc="left", weight="bold", fontsize=13)
    ax.grid(axis="y", alpha=0.2)
    bx.grid(axis="y", alpha=0.2)
    f.legend(
        *ax.get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.97, 0.85),
        loc="upper right",
    )
    export(f, out, "01-budget")
    f = fig(
        "PHASE 02   /   02     DECODER PREFIX",
        "Where do predictions first go wrong?",
        "Mixed-length model, seed 17. Steps 1–6 have 320, 320, 256, 192, 128 and 64 targets. Chance per state is 1/5.",
    )
    g = f.add_gridspec(1, 3, left=0.075, right=0.97, bottom=0.20, top=0.72, wspace=0.20)
    for j, u in enumerate([180, 900, 3000]):
        ax = f.add_subplot(g[0, j])
        xs = list(range(1, 7))
        ax.axhline(0.2, color=MUTED, ls=":", lw=1.3)
        for mode, lab, col, shape in [
            ("tf", "True prefix", BLUE, "o"),
            ("ar", "Predicted prefix", RUST, "s"),
        ]:
            yy = [
                float(
                    metric(
                        split="validation",
                        kind="transformer",
                        condition="mixed",
                        seed=17,
                        update=u,
                        cohort="val",
                        mode=mode,
                        step=t,
                    )["accuracy"]
                )
                for t in xs
            ]
            ax.plot(xs, yy, label=lab, color=col, marker=shape, lw=2)
        ax.set(ylim=(-0.02, 1.05), xticks=xs, xlabel="Prediction step")
        ax.set_title(f"{u:,} updates", loc="left", weight="bold")
        ax.grid(axis="y", alpha=0.18)
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Validation accuracy")
            f.legend(
                *ax.get_legend_handles_labels(),
                ncol=2,
                loc="upper right",
                bbox_to_anchor=(0.97, 0.85),
                frameon=False,
            )
    export(f, out, "02-prefix")
    f = fig(
        "PHASE 02   /   03     INTERVENTION",
        "Remove the aligned operation, keep the weights",
        "Validation only. Each arrow compares one frozen aligned model with and without the extra decoder input; there is no retraining.",
    )
    g = f.add_gridspec(1, 2, left=0.09, right=0.95, bottom=0.22, top=0.72, wspace=0.26)
    for j, co in enumerate(["val", "val-long"]):
        ax = f.add_subplot(g[0, j])
        ax.set_title(
            ["Training lengths  |  2–6", "Longer queries  |  7–12"][j],
            loc="left",
            weight="bold",
            fontsize=14,
        )
        for i, seed in enumerate([17, 29]):
            ys = [
                float(
                    metric(
                        split="validation",
                        kind=k,
                        condition="mixed",
                        seed=seed,
                        update=3000,
                        cohort=co,
                        mode="ar",
                        step="all",
                    )["exact"]
                )
                for k in ("aligned", "aligned-off")
            ]
            ax.annotate(
                "",
                xy=(ys[1], i),
                xytext=(ys[0], i),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=2),
            )
            ax.scatter(ys, [i, i], s=75, c=[TEAL, RUST], zorder=3)
            ax.text(ys[1] + 0.02, i + 0.12, f"{ys[1]:.1%}", color=RUST, fontsize=11)
            ax.text(ys[0] - 0.02, i + 0.12, "100%", ha="right", color=TEAL, fontsize=11)
        ax.set(
            xlim=(-0.04, 1.05),
            ylim=(-0.45, 1.5),
            yticks=[0, 1],
            yticklabels=["Seed 17", "Seed 29"],
            xlabel="Free-running exact sequence accuracy",
        )
        ax.grid(axis="x", alpha=0.15)
    export(f, out, "03-ablation")
    f = fig(
        "PHASE 02   /   04     FROZEN CONFIRMATION",
        "Testing on 64 entirely new rule sets",
        "Points are separate training seeds, not independent datasets. Short: 640 sequences; long: 768. The T1 loop uses an external scheduler.",
    )
    g = f.add_gridspec(1, 2, left=0.205, right=0.96, bottom=0.22, top=0.72, wspace=0.16)
    for j, co in enumerate(["short", "long"]):
        ax = f.add_subplot(g[0, j])
        ax.set_title(["L = 2–6", "L = 7–12"][j], loc="left", weight="bold")
        for i, k in enumerate(["transformer", "aligned", "single"]):
            for ss, col, off, marker in [(17, BLUE, -0.11, "o"), (29, RUST, 0.11, "s")]:
                y = float(
                    metric(
                        split="confirmation",
                        kind=k,
                        condition="mixed",
                        seed=ss,
                        update=0 if k == "single" else 3000,
                        cohort=co,
                        mode="ar",
                        step="all",
                    )["exact"]
                )
                ax.scatter(
                    y,
                    2 - i + off,
                    marker=marker,
                    color=col,
                    s=65,
                    label=f"Seed {ss}" if i == 0 else None,
                    zorder=3,
                )
        ax.set(
            xlim=(-0.025, 1.045),
            ylim=(-0.4, 2.4),
            yticks=[2, 1, 0],
            xlabel="Exact sequence accuracy",
        )
        ax.set_yticklabels(
            ["Original encoder–decoder", "Operation-aligned decoder", "T1 + explicit loop"]
            if j == 0
            else []
        )
        ax.grid(axis="x", alpha=0.22)
        if j == 0:
            f.legend(
                *ax.get_legend_handles_labels(),
                ncol=2,
                loc="upper right",
                bbox_to_anchor=(0.97, 0.85),
                frameon=False,
            )
    export(f, out, "04-confirmation")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=HERE / "results")
    a = p.parse_args()
    out = new_run("p2-figures")
    charts(a.archive, out)
    print(out)
