"""E02-GN01: read-only postprocessing of a completed MNIST measurement (no ML runtime)."""
import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter, PercentFormatter
import numpy as np

# Fixed for this seven-group figure set. All detailed panels use the SAME zero-anchored bins.
COLORS = {16: "#705187", 32: "#425991", 64: "#297FA8", 128: "#177E75",
          256: "#65752C", 512: "#AD6829", 1024: "#AD494F"}
MARKERS = dict(zip(COLORS, ("o", "s", "^", "D", "v", "P", "h")))
BIN_WIDTH = 0.02
WINDOWS = (("wide", "A   宽窗", (0.0, 2.0), (16, 32, 64, 128)),
           ("zoom", "B   放大窗", (0.10, 0.60), (128, 256, 512, 1024)))
REL_ZOOM = (0.65, 1.60)
METRICS = (("mean", "均值"), ("median", "中位数"), ("p95", "第 95 百分位"),
           ("sample_sd", "样本标准差"), ("rmse", "均方根误差"))
INK, MUTED, GRID, FRAME = "#1D2C35", "#4F606B", "#DFE5E8", "#AAB6BC"
DASH = (0, (3.5, 2.5))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprints(folder):
    hashes = {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        with path.open("rb") as f:
            hashes[path.relative_to(folder).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashes


def load_measurement(src):
    cfg = read_json(src / "config.json")
    ref = read_json(src / "reference_check.json")
    norm = float(ref["reference_norm"])
    if not (cfg["stage"] == "measure" and cfg["dataset"] == "mnist" and (src / "COMPLETE").is_file()
            and ref["passed"] and ref["relative_defined"] and norm > 0):
        raise ValueError("A completed MNIST measurement with a verified, positive reference norm is required.")
    np.testing.assert_allclose(np.linalg.norm(np.load(src / "reference_gradient.npy", allow_pickle=False)),
                               norm, rtol=1e-12, atol=0)
    draws, stats = read_csv(src / "draws.csv"), read_csv(src / "summary.csv")
    expected = sorted(COLORS)
    if (sorted(cfg["measurement"]["batch_sizes"]) != expected or sorted(int(r["batch_size"]) for r in stats) != expected
            or sorted({int(r["batch_size"]) for r in draws}) != expected):
        raise ValueError("The saved groups do not match this seven-group figure layout.")
    summary = {int(r["batch_size"]): r for r in stats}
    absolute, relative = {}, {}
    for b in expected:
        rows = [r for r in draws if int(r["batch_size"]) == b]
        n = int(summary[b]["repeats"])
        if n != cfg["measurement"]["repeats"] or sorted(int(r["draw"]) for r in rows) != list(range(1, n + 1)):
            raise ValueError(f"Missing, duplicate or unexpected draw ID for B={b}.")
        a = absolute[b] = np.array([float(r["abs_error"]) for r in rows])
        q = relative[b] = np.array([float(r["rel_error"]) for r in rows])
        if not (np.isfinite(a).all() and np.isfinite(q).all() and (a > 0).all() and (q > 0).all()):
            raise ValueError("A zero or unavailable error requires a non-log full view; no draw was discarded.")
        np.testing.assert_allclose(float(summary[b]["reference_norm"]), norm, rtol=1e-12, atol=0)
        np.testing.assert_allclose(q, a / norm, rtol=1e-12, atol=0)
        for name, values in (("abs", a), ("rel", q)):
            checked = (values.mean(), np.median(values), np.percentile(values, 95, method="linear"),
                       values.std(ddof=1), np.sqrt(np.mean(values**2)))
            np.testing.assert_allclose(checked, [float(summary[b][f"{name}_{k}"]) for k, _ in METRICS],
                                       rtol=1e-12, atol=0, err_msg=f"B={b}, {name} summary mismatch")
    return absolute, relative, norm, summary, cfg["n"], read_json(src / "figures" / "rmse_fit.json")


def bin_tables(absolute, tables):
    top = max(a.max() for a in absolute.values())
    scheme = {"global_25": np.linspace(0, top, 26),   # identical to the original 01_histograms.png
              "fine_002": np.arange(math.ceil(top / BIN_WIDTH) + 1) * BIN_WIDTH}
    hist, records, coverage = {}, [], {}
    for name, edges in scheme.items():
        hist[name] = {}
        for b, a in absolute.items():
            c = hist[name][b] = np.histogram(a, bins=edges)[0]   # count the ENTIRE group, not a clipped view
            if c.sum() != len(a):
                raise ValueError(f"Lost a draw: {name}, B={b}")
            records.extend((name, b, i, x, y, int(k)) for i, (x, y, k) in enumerate(zip(edges, edges[1:], c)))
    write_csv(tables / "histogram_counts.csv", "scheme batch_size bin_0based left right count", records)
    edges = scheme["fine_002"]
    for name, _, (lo, hi), groups in WINDOWS:
        left, right = round(lo / BIN_WIDTH), round(hi / BIN_WIDTH)
        # Windows align with bin edges. At the full histogram's rightmost edge only, the last bin is closed.
        for b in groups:
            a, c = absolute[b], hist["fine_002"][b]
            below = int(np.sum(a < lo))
            above = int(np.sum(a >= hi) if hi < edges[-1] else np.sum(a > hi))
            inside = int(c[left:right].sum())
            if below + inside + above != len(a):
                raise ValueError(f"Window counts do not reconcile: {name}, B={b}")
            coverage[name, b] = (len(a), below, inside, above)
    write_csv(tables / "window_coverage.csv", "window batch_size x_min x_max bin_width n below inside above",
              ((name, b, *span, BIN_WIDTH, *coverage[name, b]) for name, _, span, groups in WINDOWS for b in groups))
    return scheme, hist, coverage


def ecdf_tables(relative, tables):
    curves, thresholds, points = {}, [], []
    for b, q in relative.items():
        x, freq = np.unique(q, return_counts=True)
        ranks = np.cumsum(freq)
        curves[b] = x, ranks / len(q)    # right-continuous F(x) = count(q <= x) / n, including ties
        le = int(np.searchsorted(np.sort(q), 1.0, side="right"))
        gt, eq = int(np.count_nonzero(q > 1.0)), int(np.count_nonzero(q == 1.0))
        if le + gt != len(q):
            raise ValueError(f"F(1) and strict exceedances disagree for B={b}.")
        thresholds.append((b, len(q), gt, gt / len(q), 100 * gt / len(q), eq, le, le / len(q)))
        points.extend((b, v, int(k), int(c), c / len(q)) for v, k, c in zip(x, freq, ranks))
    write_csv(tables / "relative_gt1.csv", "batch_size n_draws n_gt_1 fraction_gt_1 percent_gt_1 n_eq_1 n_le_1 ecdf_at_1", thresholds)
    write_csv(tables / "ecdf_points.csv", "batch_size rel_error count_at_value cumulative_count ecdf", points)
    return curves


def configure_style():
    installed = set(font_manager.get_font_names())
    font = next((f for f in ("DengXian", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC") if f in installed), None)
    if not font:
        raise ValueError("Install a Simplified Chinese font, e.g. Noto Sans CJK SC, then rerun in a new directory.")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [font, "DejaVu Sans"], "font.size": 11,
                         "pdf.fonttype": 42, "path.simplify": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": FRAME, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "axes.linewidth": .7, "axes.labelsize": 11.5, "axes.labelpad": 7,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .7, "ytick.major.width": .7,
                         "text.color": INK, "legend.frameon": False, "grid.color": GRID, "grid.linewidth": .65,
                         "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white"})
    return font


def page(number, title, subtitle, footnote, size):
    fig = plt.figure(figsize=size)
    h = size[1]
    fig.text(.063, 1 - .22/h, "MNIST   /   E02-GN01     ·     TRACK A", fontsize=9.2, weight="bold", color=MUTED, va="top")
    fig.text(.95, 1 - .22/h, f"图 {number:02d}", fontsize=9.5, ha="right", color=MUTED, va="top")
    fig.text(.062, 1 - .48/h, title, fontsize=22, weight="bold", va="top")
    fig.text(.063, 1 - .95/h, subtitle, fontsize=11.5, color=MUTED, va="top")
    fig.text(.063, .17/h, footnote, fontsize=10, color=MUTED, va="bottom")
    return fig


def reference(ax, value, vertical=True, zorder=4):
    draw = ax.axvline if vertical else ax.axhline
    line = draw(value, color=INK, ls=DASH, lw=1.25, zorder=zorder)
    line.set_path_effects([patheffects.Stroke(linewidth=2.4, foreground="white", alpha=.85), patheffects.Normal()])


def bars(ax, b, counts, edges, span, ymax, norm):
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=COLORS[b], edgecolor="white", linewidth=.35)
    ax.grid(axis="y")
    ax.set(xlim=span, ylim=(0, ymax))  # viewport only: the input heights already include every draw
    reference(ax, norm)
    ax.set_title(f"B = {b}", loc="left", fontsize=11.5, fontweight="bold", pad=5)


def global_hist(edges, hist, norm, n):
    title = "绝对误差分布：全局对照"
    fig = page(1, title, f"七组使用相同的横、纵坐标与原图的 25 个等宽分箱；每组 {n} 次。",
               "横轴为批次梯度与完整梯度之差的 L2 模长。柱高是次数，不是概率密度。", (12, 6.45))
    gs = fig.add_gridspec(2, 4, left=.082, right=.97, top=.753, bottom=.163, wspace=.21, hspace=.45)
    ymax = 10 * math.ceil(max(c.max() for c in hist.values()) / 10)
    for i, (b, c) in enumerate(hist.items()):
        ax = fig.add_subplot(gs[i//4, i%4]); bars(ax, b, c, edges, (0, edges[-1]), ymax, norm)
        ax.set_xticks(np.arange(0, edges[-1], 1)); ax.set_yticks(np.linspace(0, ymax, 4, dtype=int))
        ax.tick_params(labelleft=(i%4 == 0))
    key = fig.add_subplot(gs[1, 3]); key.set_axis_off()
    key.plot([.01, .24], [.78, .78], color=INK, lw=1.6, ls=DASH, transform=key.transAxes)
    key.text(.28, .78, "完整梯度模长", transform=key.transAxes, va="center", weight="bold")
    key.text(.01, .52, f"参考线  =  {norm:.6f}", transform=key.transAxes)
    key.text(.01, .32, f"箱宽  =  {edges[1]:.4f}", transform=key.transAxes)
    key.text(.01, .12, f"全域  0 至 {edges[-1]:.4f}", transform=key.transAxes, color=MUTED)
    fig.text(.027, .466, "抽样次数", rotation=90, ha="center", va="center", fontsize=12)
    fig.text(.52, .067, "绝对误差（L2）", ha="center", fontsize=12)
    return fig


def detailed_hist(edges, hist, coverage, norm):
    fig = page(2, "绝对误差分布：同一细分箱，两种观察范围",
               f"分箱从 0 起对齐，箱宽 {BIN_WIDTH:.3f}；虚线为完整梯度模长 {norm:.6f}。B = 128 在两栏重复，便于对照。",
               "两栏横、纵范围不同；窗外观测仍计入全域频数。参考线穿过一个分箱，精确越线次数请读逐次值统计表。", (12, 8.55))
    gs = fig.add_gridspec(4, 2, left=.079, right=.965, top=.755, bottom=.12, hspace=.74, wspace=.15)
    for col, (name, label, (lo, hi), groups) in enumerate(WINDOWS):
        l, r = round(lo / BIN_WIDTH), round(hi / BIN_WIDTH)
        peak = max(hist[b][l:r].max() for b in groups)
        step = 5 if peak <= 15 else 10
        ymax = step * math.ceil(peak / step)
        x = gs[0, col].get_position(fig).x0
        fig.text(x, .812, f"{label}   {lo:.2f}–{hi:.2f}     /     纵轴 0–{ymax} 次", fontsize=13, weight="bold")
        for row, b in enumerate(groups):
            ax = fig.add_subplot(gs[row, col]); bars(ax, b, hist[b], edges, (lo, hi), ymax, norm)
            n, below, inside, above = coverage[name, b]
            ax.set_title(f"窗内 {inside}/{n}   ·   窗外 {below + above}", loc="right", fontsize=10, color=MUTED, pad=5)
            ax.set_yticks(np.arange(0, ymax + 1, step)); ax.set_xticks(np.linspace(lo, hi, 6) if col else np.linspace(lo, hi, 5))
            ax.tick_params(labelbottom=(row == len(groups) - 1))
    fig.text(.022, .443, "抽样次数", rotation=90, ha="center", va="center", fontsize=12)
    fig.text(.519, .052, "绝对误差（L2）", ha="center", fontsize=12)
    return fig


def tick_numbers(ax, which="x"):
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def ecdf_plot(curves):
    low_exp = math.floor(math.log2(min(1., min(x[0] for x, _ in curves.values()))))
    high_exp = math.ceil(math.log2(max(1., max(x[-1] for x, _ in curves.values()))))
    full = (2.**low_exp, 2.**high_exp)
    fig = page(3, "相对误差的经验累积分布（ECDF）",
               "在横坐标 r 处，台阶高度表示相对误差不超过 r 的抽样比例。竖虚线标记 r = 1。",
               "两面板均按各组全部抽样计算，未平滑、未在放大窗内重新归一化。符号标出累计比例首次达到 50% 的观测。", (12, 5.85))
    gs = fig.add_gridspec(1, 2, left=.083, right=.96, bottom=.26, top=.70, wspace=.14)
    handles = []
    for j, (label, span) in enumerate(((f"A   全域 · 对数横轴（{full[0]:g}–{full[1]:g} 倍）", full),
                                      (f"B   阈值附近 · 线性横轴（{REL_ZOOM[0]:.2f}–{REL_ZOOM[1]:.2f} 倍）", REL_ZOOM))):
        ax = fig.add_subplot(gs[0, j]); ax.set_title(label, loc="left", fontsize=13, weight="bold", pad=10)
        if not j:
            ax.set_xscale("log", base=2); ax.set_xticks([2.**p for p in range(low_exp, high_exp + 1)]); tick_numbers(ax)
        else:
            ax.set_xticks([.65, .8, 1., 1.2, 1.4, 1.6]); tick_numbers(ax)
        for b, (x, f) in curves.items():
            # F is defined on the whole line: extend the horizontal tails, clip only the axes.
            ax.step(np.r_[min(full[0], REL_ZOOM[0]), x, max(full[1], REL_ZOOM[1])], np.r_[0., f, 1.],
                    where="post", lw=1.55, color=COLORS[b], zorder=2)
            k = np.searchsorted(f, .5)
            ax.plot(x[k], f[k], marker=MARKERS[b], ms=5, color=COLORS[b], mec="white", mew=.6, zorder=3)
            if not j:
                handles.append(Line2D([], [], lw=1.6, marker=MARKERS[b], ms=5, color=COLORS[b], label=f"B = {b}"))
        reference(ax, 1., zorder=1.6); ax.set(xlim=span, ylim=(-.02, 1.025), xlabel="相对误差 r（倍）")
        ax.set_yticks([0, .25, .5, .75, 1.]); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.grid(axis="y")
        if not j:
            ax.set_ylabel("累计抽样比例")
        else:
            ax.tick_params(labelleft=False)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.52,.105), ncol=7, fontsize=10.5, columnspacing=1.45, handlelength=1.7)
    return fig


def box_plot(absolute, norm):
    fig = page(4, "绝对误差的组间分布：箱线图",
               f"横轴使用对数刻度，箱体与须仍按原始 L2 误差计算。竖虚线是完整梯度模长 {norm:.6f}。",
               "箱体为第 25 至 75 百分位，黑线为中位数；须延至 1.5 倍四分位距界限内的最远观测，界外观测均以空心点保留。", (11.5, 5.8))
    ax = fig.add_axes((.14, .19, .81, .55))
    box = ax.boxplot(list(absolute.values()), orientation="horizontal", widths=.53, whis=1.5, showfliers=True,
                     patch_artist=True, manage_ticks=False, medianprops={"color": INK, "lw": 1.8},
                     flierprops={"marker": "o", "markersize": 4.5, "markerfacecolor": "none"})
    for i, b in enumerate(absolute):
        c = COLORS[b]; box["boxes"][i].set(facecolor=to_rgba(c, .27), edgecolor=c, linewidth=1.25)
        box["fliers"][i].set(markeredgecolor=c, markeredgewidth=1.25)
        for artist in box["whiskers"][2*i:2*i+2] + box["caps"][2*i:2*i+2]:
            artist.set(color=c, linewidth=1.15)
    ax.set_xscale("log"); ax.set_xticks([.1, .15, .2, .3, .5, 1, 2, 3, 5]); tick_numbers(ax); ax.grid(axis="x")
    data = np.concatenate(list(absolute.values())); ax.set_xlim(min(.1, data.min()*.94), max(5.25, data.max()*1.09))
    ax.set_yticks(range(1, len(absolute) + 1), labels=[f"B = {b}" for b in absolute]); ax.set_ylim(len(absolute)+.55, .45)
    ax.set_xlabel("绝对误差（L2，对数刻度）"); reference(ax, norm, zorder=1.6)
    return fig


def statistic_profiles(summary, norm):
    fig = page(5, "误差统计量随批大小的变化",
               "五个面板使用相同刻度。左侧读绝对量，右侧读相对量（绝对量除以完整梯度模长）；横虚线对应相对量 1。",
               "各点依次对应 B = 16、32、64、128、256、512、1024。样本标准差使用 $n-1$ 分母，第 95 百分位使用线性插值。", (13, 5.05))
    gs = fig.add_gridspec(1, 5, left=.081, right=.919, bottom=.24, top=.65, wspace=.15)
    sizes = np.array(list(summary)); values = np.array([[float(s[f"abs_{k}"]) for s in summary.values()] for k, _ in METRICS])
    ylim = (.78*values.min(), 1.25*values.max())
    for j, ((_, label), v) in enumerate(zip(METRICS, values)):
        ax = fig.add_subplot(gs[0, j]); ax.set_title(label, fontsize=12.5, loc="left", weight="bold", pad=9)
        ax.set_yscale("log"); ax.set_xscale("log", base=2); ax.grid(axis="y")
        ax.set_xticks(sizes[::2], labels=[str(b) for b in sizes[::2]]); ax.set_xlim(sizes[0]/1.28, sizes[-1]*1.28)
        ax.set_yticks([.025, .05, .1, .2, .5, 1, 2]); tick_numbers(ax, "y"); ax.set_ylim(ylim)
        ax.tick_params(axis="y", which="minor", left=False); ax.tick_params(labelleft=(j==0))
        if j == 0:
            ax.set_ylabel("绝对量（L2）")
        reference(ax, norm, vertical=False)
        ax.plot(sizes, v, lw=1.25, color=MUTED, zorder=5)
        ax.scatter(sizes, v, color=list(COLORS.values()), edgecolor="white", linewidth=.65, s=34, zorder=6)
        if j == len(METRICS)-1:
            relative_axis = ax.secondary_yaxis("right", functions=(lambda y: y/norm, lambda q: q*norm))
            relative_axis.set_yticks([.2, .5, 1, 2, 5, 10, 20]); tick_numbers(relative_axis, "y")
            relative_axis.tick_params(which="minor", right=False); relative_axis.set_ylabel("相对量（倍）")
    fig.text(.5, .10, "测量批大小 B（横、纵轴均为对数刻度）", ha="center", fontsize=12)
    return fig


def scaling_plot(summary, n, fit, tables):
    sizes = np.array(list(summary)); measured = np.array([float(r["abs_rmse"]) for r in summary.values()])
    b0, r0 = fit["anchor_batch"], fit["anchor_rmse"]
    if fit["population_n"] != n or fit["fit_sizes"] != sizes.tolist() or r0 != float(summary[b0]["abs_rmse"]):
        raise ValueError("Saved fit and summary do not describe the same data.")

    def references(b):
        base = r0*np.sqrt(b0/b)
        return base, base*np.sqrt((n-b)/(n-b0)), np.exp(fit["intercept"]) * b**fit["slope"]

    baseline, fpc, fitted = references(sizes)
    pct = lambda value, base: 100*(value/base - 1)
    write_csv(tables / "rmse_comparison.csv", "batch_size measured_rmse reference_B_mhalf reference_fpc archived_fit measured_pct_from_reference fpc_pct_from_reference fit_pct_from_reference",
              zip(sizes, measured, baseline, fpc, fitted, pct(measured,baseline), pct(fpc,baseline), pct(fitted,baseline)))
    fig = page(6, "均方根误差：实测值与参考曲线",
               r"左图只画实测绝对 RMSE；右图显示 $(y/R_B-1)\times 100\%$，其中 $R_B$ 是同一批大小对应的 $B^{-1/2}$ 基准值。",
               f"两条尺度参考均锚定 B = {b0} 的实测值；有限总体修正使用 N = {n:,}。拟合直接读取原运行的等权对数拟合，不重新估计。", (12, 5.9))
    gs = fig.add_gridspec(1, 2, left=.09, right=.96, bottom=.25, top=.69, wspace=.28)
    for j, label in enumerate(("A   实测 RMSE · 双对数", "B   相对基准的偏离 · 纵轴线性")):
        ax = fig.add_subplot(gs[0, j]); ax.set_title(label, loc="left", fontsize=13, weight="bold", pad=10)
        ax.set_xscale("log", base=2); ax.set_xticks(sizes, labels=[str(b) for b in sizes]); ax.set_xlim(sizes[0]/1.16, sizes[-1]*1.16)
        ax.set_xlabel("测量批大小 B"); ax.grid(axis="y")
        if j == 0:
            ax.set_yscale("log"); ax.set_yticks([.15, .2, .3, .5, 1, 1.5]); tick_numbers(ax, "y")
            ax.set_ylim(measured.min()*.87, measured.max()*1.13); ax.set_ylabel("绝对 RMSE（L2）")
            ax.plot(sizes, measured, lw=1.4, color=MUTED)
            ax.scatter(sizes, measured, color=list(COLORS.values()), s=44, edgecolor="white", linewidth=.65, zorder=5)
        else:
            grid = np.geomspace(sizes[0], sizes[-1], 256); base, finite, pred = references(grid)
            ax.axhline(0, ls="-", lw=1.1, color=FRAME)
            ax.plot(grid, pct(finite,base), ls=(0,(1.4,1.6)), lw=1.9, color="#394E5D")
            ax.plot(grid, pct(pred,base), ls=(0,(6,3)), lw=1.55, color="#756754")
            ax.scatter(sizes, pct(measured,baseline), color=list(COLORS.values()), s=44, edgecolor="white", linewidth=.65, zorder=5)
            ax.set_ylabel("相对基准的偏离（%）"); ax.margins(y=.16); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}%"))
    legend = [Line2D([],[],ls="none",marker="o",ms=6,color=INK,label="实测点"),
              Line2D([],[],color=FRAME,lw=1.3,label=r"基准 $B^{-1/2}$（0%）"),
              Line2D([],[],color="#394E5D",ls=(0,(1.4,1.6)),lw=1.9,label="有限总体修正"),
              Line2D([],[],color="#756754",ls=(0,(6,3)),lw=1.55,label=f"原拟合（斜率 {fit['slope']:.4f}）")]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.52,.105), ncol=4, fontsize=10.5, handlelength=2.6, columnspacing=2)
    return fig


def main(source, destination):
    src, out = source.resolve(strict=True), destination.resolve()
    if out == src or out.is_relative_to(src):
        raise ValueError("Never write into the input run.")
    if out.exists():
        raise FileExistsError(f"Choose a new, unused output directory: {out}")
    before = fingerprints(src)
    a, q, norm, summary, population, fit = load_measurement(src)
    font = configure_style()
    out.mkdir(exist_ok=False); tables = out / "tables"; tables.mkdir()
    edges, hist, coverage = bin_tables(a, tables); curves = ecdf_tables(q, tables)
    with PdfPages(out / "E02-GN01_figures.pdf", metadata={"Title": "E02-GN01 | MNIST | Track A", "Creator": "Matplotlib", "CreationDate": None, "ModDate": None}) as pdf:
        def save(stem, fig):
            fig.savefig(out / f"{stem}.png", dpi=300)
            pdf.savefig(fig)
            plt.close(fig)
        save("01_hist_global", global_hist(edges["global_25"], hist["global_25"], norm, len(next(iter(a.values())))))
        save("02_hist_detail", detailed_hist(edges["fine_002"], hist["fine_002"], coverage, norm))
        save("03_relative_ecdf", ecdf_plot(curves))
        save("04_boxplots", box_plot(a, norm))
        save("05_error_statistics", statistic_profiles(summary, norm))
        save("06_rmse_scaling", scaling_plot(summary, population, fit, tables))
    after = fingerprints(src)
    if before != after:
        raise RuntimeError("Input files changed during postprocessing; do not use this output.")
    manifest = {"source_run": src.name, "dataset": "mnist", "source_file_count": len(before),
                "source_files_unchanged": before == after, "source_sha256": before,
                "draw_ids_and_counts_checked": {b: len(x) for b, x in a.items()}, "reference_norm": norm,
                "checked": ["saved reference vector norm", "relative = absolute / reference norm, row by row",
                            "five saved summary statistics in each of two units", "group totals for both histograms and each window",
                            "strict exceedance equals n minus count at or below 1", "archived fit group list, N and anchor"],
                "fine_bin_width": BIN_WIDTH, "global_bin_width": float(edges["global_25"][1]),
                "full_histogram_range": [0., float(edges["global_25"][-1])], "relative_ecdf_zoom": REL_ZOOM,
                "png_dpi": 300, "python": platform.python_version(), "numpy": np.__version__, "matplotlib": mpl.__version__,
                "font": font, "plot_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "verification.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{sum(map(len,a.values()))} saved draws; 6 figures; {len(before)} source files unchanged.\n{out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing, completed measure_... directory (read only)")
    parser.add_argument("destination", type=Path, help="New output directory outside the source; must not exist")
    args = parser.parse_args()
    main(args.source, args.destination)
