"""Three presentation figures, all markers derived from released CSV measurements."""

import argparse
from pathlib import Path
import numpy as np
from fixtures import DESIGN, HERE, new_run, table
from plot import fig, export, TEAL, BLUE, RUST, PURPLE, MUTED

LABEL = {
    "C0": "Off",
    "C1": "Aligned",
    "C2": "Cyclic shift",
    "C3": "Shuffled",
    "C4": "Unrelated",
    "P": "One error",
}
COLORS = [MUTED, TEAL, BLUE, PURPLE, RUST]


def charts(root, out):
    ss = table(root / "scores.csv")
    hist = table(root / "history.csv")
    choice = table(root / "conflict-choice.csv")

    def select(rows, **kwargs):
        return [r for r in rows if all(r[k] == str(v) for k, v in kwargs.items())]

    def one(rows, **kwargs):
        v = select(rows, **kwargs)
        assert len(v) == 1, kwargs
        return v[0]

    def note_axes(ax):
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)

    f = fig(
        "PHASE 03   /   01     FROZEN INTERVENTION",
        "Which operation does the decoder execute?",
        "Conflict = different next states from the same true prefix. Counts are per seed; both seeds saw the same validation queries.",
    )
    g = f.add_gridspec(1, 2, left=0.08, right=0.965, top=0.71, bottom=0.24, wspace=0.28)
    ax, bx = [f.add_subplot(g[0, i]) for i in range(2)]
    for i, c in enumerate(["C1", "C2", "C3", "C4", "P", "C0"]):
        for seed, mark, off in [(17, "o", -0.07), (29, "s", 0.07)]:
            r = one(ss, arm="A", side=c, seed=seed, cohort="val", mode="ar")
            ax.scatter(
                i + off,
                float(r["exact"]),
                s=58,
                color=TEAL if seed == 17 else BLUE,
                marker=mark,
                label=f"Seed {seed}" if i == 0 else None,
            )
    labels = ["Aligned", "Shift", "Shuffle", "Unrelated", "Step 2 only", "Off"]
    ax.set(
        xticks=range(6),
        xticklabels=labels,
        ylim=(-0.025, 1.06),
        ylabel="Free-running exact sequence accuracy",
    )
    ax.tick_params(axis="x", labelrotation=25)
    ax.set_title("All steps correct?   |   L = 2–6", weight="bold", loc="left", fontsize=14)
    note_axes(ax)
    cats = ["C2", "C3", "C4", "P"]
    counts = [int(one(choice, arm="A", side=c, cohort="val", seed=17)["conflicts"]) for c in cats]
    for j, (key, col, lbl) in enumerate(
        [("true_correct", MUTED, "True operation"), ("side_correct", RUST, "Supplied operation")]
    ):
        vals = []
        for c in cats:
            q = select(choice, arm="A", side=c, cohort="val")
            vals.append(sum(int(r[key]) for r in q) / sum(int(r["conflicts"]) for r in q))
        bx.bar(np.arange(4) + (j - 0.5) * 0.37, vals, 0.35, label=lbl, color=col)
    bx.set(
        xticks=range(4),
        xticklabels=[
            f"{label}\n(n={n})"
            for label, n in zip(["Shift", "Shuffle", "Unrelated", "Step 2 only"], counts)
        ],
        ylim=(0, 1.07),
        ylabel="Fraction of conflict predictions",
    )
    bx.set_title("On conflict: which result is predicted?", weight="bold", loc="left", fontsize=14)
    note_axes(bx)
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=2, fontsize=11)
    export(f, out, "01-frozen")
    f = fig(
        "PHASE 03   /   02     MATCHED TRAINING",
        "When do the five training conditions learn?",
        "Same 1,920 training episodes and matched mini-batches. Each line is one trajectory, not a mean or a selected checkpoint.",
    )
    g = f.add_gridspec(1, 2, left=0.08, right=0.96, top=0.70, bottom=0.19, wspace=0.16)
    for j, seed in enumerate(DESIGN["seeds"]):
        ax = f.add_subplot(g[0, j])
        for c, col in zip(DESIGN["conditions"], COLORS):
            rs = select(hist, seed=seed, condition=c)
            ax.plot(
                [int(r["update"]) for r in rs],
                [float(r["val_acc"]) for r in rs],
                color=col,
                lw=1.8,
                label=LABEL[c],
            )
        ax.axhline(0.95, color=MUTED, ls=":", lw=1)
        ax.set(xlabel="Adam updates", ylim=(0.10, 1.055), xticks=[0, 900, 1800, 3000])
        ax.set_title(f"Seed {seed}", loc="left", weight="bold")
        note_axes(ax)
        if not j:
            ax.set_ylabel("True-prefix validation token accuracy")
            f.legend(
                *ax.get_legend_handles_labels(),
                ncol=5,
                loc="upper center",
                bbox_to_anchor=(0.52, 0.85),
                frameon=False,
                fontsize=11,
            )
    export(f, out, "02-learning")
    f = fig(
        "PHASE 03   /   03     TRAIN / EVALUATE WITH THE SAME SIGNAL",
        "Short-query success need not carry to long queries",
        "Matched seeds at 3,000 updates. Development rules only: 320 short and 384 long queries. No test set was reopened.",
    )
    g = f.add_gridspec(1, 2, left=0.16, right=0.96, top=0.71, bottom=0.18, wspace=0.18)
    for j, co in enumerate(["val", "val-long"]):
        ax = f.add_subplot(g[0, j])
        ax.set_title(
            ["L = 2–6   |   Training lengths", "L = 7–12   |   Longer queries"][j],
            loc="left",
            weight="bold",
            fontsize=15,
        )
        for i, c in enumerate(DESIGN["conditions"]):
            vals = [
                float(
                    one(ss, arm="B", trained=c, side=c, update=3000, seed=s, cohort=co, mode="ar")[
                        "exact"
                    ]
                )
                for s in DESIGN["seeds"]
            ]
            y = 4 - i
            ax.plot(vals, [y - 0.10, y + 0.10], color="#CBD7D6", lw=1.4)
            for idx, (marker, col) in enumerate([("o", TEAL), ("s", RUST)]):
                ax.scatter(
                    vals[idx],
                    y + [-0.10, 0.10][idx],
                    color=col,
                    marker=marker,
                    s=58,
                    label=f"Seed {DESIGN['seeds'][idx]}" if i == 0 else None,
                    zorder=2,
                )
        ax.set(
            xlim=(-0.035, 1.045),
            ylim=(-0.45, 4.48),
            yticks=range(5),
            yticklabels=[LABEL[c] for c in DESIGN["conditions"][::-1]] if not j else [],
            xlabel="Free-running exact sequence accuracy",
        )
        ax.grid(axis="x", alpha=0.18)
        if not j:
            f.legend(
                *ax.get_legend_handles_labels(),
                ncol=2,
                frameon=False,
                loc="upper right",
                bbox_to_anchor=(0.95, 0.85),
            )
    export(f, out, "03-transfer")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=HERE / "results")
    a = p.parse_args()
    out = new_run("p3-figures")
    charts(a.archive, out)
    print(out)
