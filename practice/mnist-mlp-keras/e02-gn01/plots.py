"""Replot the two saved CSVs using their run configuration; no gradient or optimizer calls."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullFormatter
import numpy as np


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def rmse_scaling(sizes, rmse, n):
    """OLS on measured positive log pairs; both shape references share one measured anchor."""
    positive = rmse > 0
    anchorable = np.flatnonzero(positive & (sizes < n))  # FPC is exactly zero at B=N.
    out = dict(population_n=n, fit="unweighted OLS: ln(abs_RMSE) = intercept + slope * ln(B)",
               fit_sizes=sizes[positive].tolist(), zero_rmse_sizes=sizes[~positive].tolist(),
               slope=None, intercept=None, anchor_batch=None, anchor_rmse=None,
               reference_shapes=["1/sqrt(B)", "sqrt((N-B)/(N-1))/sqrt(B)"],
               normalization="each reference scaled to measured RMSE at smallest positive B<N")
    if positive.sum() >= 2:
        slope, intercept = np.polyfit(np.log(sizes[positive]), np.log(rmse[positive]), 1)
        out.update(slope=float(slope), intercept=float(intercept))
    if anchorable.size:
        i = anchorable[0]  # caller sorted by B
        out.update(anchor_batch=int(sizes[i]), anchor_rmse=float(rmse[i]))
    return out


def render_plots(source, destination):
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    groups = sorted(read_rows(source / "summary.csv"), key=lambda row: int(row["batch_size"]))
    draws = read_rows(source / "draws.csv")
    sizes = np.array([int(row["batch_size"]) for row in groups])
    cfg = config["measurement"]
    if sizes.tolist() != sorted(cfg["batch_sizes"]) or any(int(r["repeats"]) != cfg["repeats"] for r in groups):
        raise ValueError("Summary does not contain all configured groups and repeats")
    errors = [np.array([float(d["abs_error"]) for d in draws if int(d["batch_size"]) == b]) for b in sizes]
    if [len(a) for a in errors] != [int(r["repeats"]) for r in groups] or sum(map(len, errors)) != len(draws):
        raise ValueError("Draw counts do not match the saved summary")
    destination.mkdir(exist_ok=False)
    tag = "Synthetic check (not MNIST)" if config["dataset"] == "synthetic" else "MNIST / E02-GN01"

    def save(fig, title, stem, *, close=True):
        fig.suptitle(f"{tag}  |  {title}")
        fig.savefig(destination / (stem + ".png"), dpi=150)
        if close:
            plt.close(fig)

    # One set of bin edges spanning EVERY draw; axes and count units shared by all panels.
    all_errors = np.concatenate(errors)
    upper = float(all_errors.max())
    edges = np.linspace(0, upper if upper > 0 else 1.0, 26)  # last bin includes its right edge
    cols = min(3, len(sizes))
    fig, axes = plt.subplots((len(sizes) + cols - 1) // cols, cols, squeeze=False, sharex=True, sharey=True,
                             figsize=(3.6 * cols, 2.5 * ((len(sizes) + cols - 1) // cols)), layout="constrained")
    for ax, b, group in zip(axes.flat, sizes, errors):
        ax.hist(group, bins=edges, color="#377b99", edgecolor="white", linewidth=0.5)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlim=(edges[0], edges[-1]), title=f"B = {b}   (n = {len(group)})")
    for ax in list(axes.flat)[len(sizes):]:
        ax.set_visible(False)
    fig.supxlabel("Absolute error (L2)")
    fig.supylabel("Draw count")
    save(fig, "Absolute error distributions / shared bins", "01_histograms")

    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.boxplot(errors, tick_labels=[str(b) for b in sizes], showfliers=True, whis=1.5)
    ax.set(xlabel="Measurement batch size (B)", ylabel="Absolute error (L2)")
    save(fig, "Absolute errors / all fliers retained", "02_boxplots")

    metrics = [("mean", "Mean"), ("sample_sd", "Sample SD"), ("median", "Median"), ("p95", "P95"), ("rmse", "RMSE")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, prefix, label in zip(axes, ("abs", "rel"), ("Absolute (L2)", "Relative (ratio)")):
        for metric, name in metrics:
            values = [float(row[f"{prefix}_{metric}"]) if row[f"{prefix}_{metric}"] else np.nan for row in groups]
            if np.isfinite(values).any():
                ax.plot(sizes, values, marker="o", ms=4, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, labels=[str(b) for b in sizes])
        ax.set(xlabel="Measurement batch size (B)", ylabel=label)
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "Undefined: reference norm <= floor", ha="center", transform=ax.transAxes)
    save(fig, "Error statistics", "03_error_statistics")

    rmse = np.array([float(row["abs_rmse"]) for row in groups])
    n = config["n"]
    fit = rmse_scaling(sizes, rmse, n)
    (destination / "rmse_fit.json").write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.set(xscale="log", yscale="log", xlabel="Measurement batch size (B)", ylabel="Absolute RMSE (L2)")
    positive = rmse > 0
    grid = np.geomspace(sizes.min(), sizes.max(), 200)
    if positive.any():
        measured, = ax.plot(sizes[positive], rmse[positive], "o-", lw=1, color="#162e50", label="Measured RMSE", zorder=4)
    else:
        ax.set_ylim(0.1, 1)  # empty log axis, not substitute observations
    if (~positive).any():
        zero_sizes = ", ".join(str(b) for b in sizes[~positive])
        ax.text(0.03, 0.03, f"Zero RMSE (not log-plottable): B={zero_sizes}", transform=ax.transAxes, fontsize=8)
    ax.set_xticks(sizes, labels=[str(b) for b in sizes])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.2)
    save(fig, "Measured RMSE / log-log axes", "04_rmse_measured", close=False)

    if positive.any():
        measured.set_linestyle("none")
    b0, r0 = fit["anchor_batch"], fit["anchor_rmse"]
    if b0 is not None:
        line = r0 * np.sqrt(b0 / grid)
        ax.plot(grid, line, "--", label=r"Reference $B^{-1/2}$ (anchored)")
        fpc_line = line * np.sqrt((n - grid) / (n - b0))  # FPC(B)/FPC(b0)
        ax.plot(grid[fpc_line > 0], fpc_line[fpc_line > 0], ":", lw=2, label="Reference + finite population (anchored)")
    if fit["slope"] is not None:
        ax.plot(grid, np.exp(fit["intercept"]) * grid ** fit["slope"], "-.", lw=1,
                label=f"Fit to measurements: slope {fit['slope']:.4f}")
    if ax.lines:
        ax.legend(fontsize=8)
    save(fig, "Measured RMSE, fitted slope and scale references", "05_rmse_references")
