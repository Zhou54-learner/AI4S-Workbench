"""Five static E01 figures. Raw data remain in the companion CSVs."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

SEEDS = range(42, 47)
FIXED = ('F1', 'F2', 'F3', 'F4', 'F5')
SCHED = ('S01', 'S02', 'S03', 'S04')
RATES = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
DECIMAL = ['0.00001', '0.0001', '0.001', '0.01', '0.1']
T = np.arange(1, 11)
INK, GRAY, TEAL = '#182d42', '#536775', '#007e80'
COL = dict(zip(SCHED, ['#216398', '#a14520', '#008171', '#815598']))
SEED_COL = ['#216398', '#a14520', '#008171', '#815598', '#887000']


def header(fig, n, title, note):
    fig.text(.055, .965, f'E01   /   MNIST MLP      ·      {n:02d} / 05', color=TEAL, size=10, weight='bold', va='top')
    fig.text(.055, .908, title, color=INK, size=18, weight='bold', va='top')
    fig.text(.055, .027, note, color=GRAY, size=9, va='bottom')


def finish(fig, out, name):
    fig.savefig(out / (name+'.png'), dpi=145, facecolor='white')
    plt.close(fig)


def panel(ax, title):
    ax.set_title(title, loc='left', color=INK, fontsize=11, pad=8, fontweight='bold')
    ax.grid(axis='y', color='#dce4e7', linewidth=.7)
    ax.set_axisbelow(True)


def draw(groups, diffs, out):
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans'],
                         'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': GRAY,
                         'ytick.color': GRAY, 'axes.edgecolor': '#b9c6cd', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.unicode_minus': False, 'legend.frameon': False})

    def values(key, metric):
        a = np.array([[r[metric] for r in groups[s, key]] for s in SEEDS])
        return a * (100 if 'accuracy' in metric else 1)

    fig, axs = plt.subplots(1, 2, figsize=(10.7, 4.9))
    fig.subplots_adjust(left=.09, right=.975, top=.72, bottom=.22, wspace=.26)
    header(fig, 1, '固定学习率扫描：同样十轮，比较五个步长', '细线：同一训练种子；粗线与误差棒：5 个种子的均值 ± 样本标准差。验证集固定，未使用测试集。')
    for ax, metric, title in zip(axs, ('val_loss', 'val_accuracy'), ('第 10 轮验证损失（对数轴）', '第 10 轮验证准确率（%）')):
        pts = np.stack([values(k, metric)[:, -1] for k in FIXED], axis=1)
        for vec in pts:
            ax.plot(RATES, vec, color='#83aaa9', marker='o', ms=3, alpha=.72, lw=.9)
        ax.errorbar(RATES, pts.mean(0), yerr=pts.std(0, ddof=1), color=INK, lw=1.8, marker='D', ms=4, capsize=4)
        if metric == 'val_loss':
            ax.set_yscale('log')
        ax.set_xscale('log'); ax.set_xticks(RATES, DECIMAL); ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel('固定学习率'); panel(ax, title)
    finish(fig, out, '01_fixed_scan')

    fig, axs = plt.subplots(2, 2, figsize=(10.7, 7.0))
    fig.subplots_adjust(left=.09, right=.974, top=.74, bottom=.12, wspace=.23, hspace=.55)
    header(fig, 2, '调度策略：从同一起始学习率出发', '彩线与色带：5 个种子的逐轮均值 ± 1 个样本标准差；灰虚线是始终使用 0.01 的 F4，不代表最优基线。')
    for ax, metric, title in zip(axs.flat, ('val_loss', 'val_accuracy', 'loss', 'accuracy'),
                                 ('验证损失', '验证准确率（%）', '训练损失', '训练准确率（%）')):
        for k in SCHED:
            a = values(k, metric); mu, sd = a.mean(0), a.std(0, ddof=1)
            ax.fill_between(T, mu-sd, mu+sd, color=COL[k], alpha=.09, linewidth=0)
            ax.plot(T, mu, color=COL[k], lw=1.6, marker='o', ms=2.7)
        ax.plot(T, values('F4', metric).mean(0), ls='--', lw=1.1, color=GRAY)
        ax.set(xticks=T, xlabel='训练轮次'); panel(ax, title)
    handles = [Line2D([], [], color=COL[k], lw=2, label=lab) for k, lab in zip(SCHED, ('S01 · 3+7', 'S02 · 平台降率', 'S03 · 5+5', 'S04 · 3+6+1'))]
    fig.legend(handles=[*handles, Line2D([], [], color=GRAY, ls='--', label='F4 · 固定')],
               loc='center', bbox_to_anchor=(.52,.807), ncol=5, columnspacing=1.7)
    finish(fig, out, '02_schedules')

    fig, ax = plt.subplots(figsize=(10.7, 5.4)); fig.subplots_adjust(left=.195, right=.97, top=.72, bottom=.16)
    header(fig, 3, '学习率演化：这一轮真正用的是哪个值？', '数据来自轮初优化器读数。预设分段的 5 个种子轨迹各自相同；S02 逐种子显示。数字在首轮与切换轮标出。')
    arr = np.array([values(k, 'learning_rate')[0] for k in ('S01','S03','S04')] + list(values('S02','learning_rate')))
    levels = -np.rint(np.log10(arr)).astype(int)-2
    colors = ['#235784', '#3b9188', '#e7cea0']
    ax.imshow(levels, cmap=ListedColormap(colors), vmin=-.5, vmax=2.5, aspect='auto', interpolation='none')
    for i, row in enumerate(levels):
        for j, level in enumerate(row):
            if j == 0 or row[j-1] != level:
                ax.text(j, i, ('0.01','0.001','0.0001')[level], ha='center', va='center', fontsize=9,
                        color='white' if level < 2 else INK, weight='bold')
    ax.set(yticks=np.arange(len(arr)), yticklabels=['S01 · 3+7', 'S03 · 5+5', 'S04 · 3+6+1']+[f'S02 · 种子 {s}' for s in SEEDS],
           xticks=np.arange(10), xticklabels=T, xlabel='训练轮次')
    ax.set_xticks(np.arange(10)-.5, minor=True); ax.set_yticks(np.arange(len(arr))-.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1); ax.tick_params(which='both', length=0, pad=6)
    ax.axhline(2.5, color='white', linewidth=3.5); ax.spines[['left','bottom']].set_visible(False)
    fig.legend(handles=[Patch(facecolor=c, label=v) for c,v in zip(colors,('0.01','0.001','0.0001'))],
               ncol=3, loc='center', bbox_to_anchor=(.52,.783))
    finish(fig, out, '03_actual_lr')

    fig, axs = plt.subplots(2, 2, figsize=(10.7, 8.3), gridspec_kw={'height_ratios':[1.65, 1]})
    fig.subplots_adjust(left=.13, right=.975, top=.76, bottom=.106, wspace=.31, hspace=.52)
    header(fig, 4, '跨种子分布：保留每一次运行', '每个点是一个种子的第 10 轮验证值；黑竖线是策略均值。上排包括全部 45 次运行；下排仅放大 4 种调度，不是筛掉较差种子。')
    for i, keys in enumerate([(*FIXED, *SCHED), SCHED]):
        for j, metric in enumerate(['val_loss','val_accuracy']):
            ax = axs[i,j]; yy = np.arange(len(keys)); pts = np.array([values(k, metric)[:,-1] for k in keys]).T
            for m, s in enumerate(SEEDS):
                ax.scatter(pts[m], yy+(m-2)*.09, s=18, color=SEED_COL[m], edgecolor='white', lw=.25, zorder=3)
            ax.scatter(pts.mean(0), yy, marker='|', s=125, color=INK, zorder=4)
            labels = [f'{k} · {DECIMAL[FIXED.index(k)]}' if k in FIXED else k for k in keys]
            ax.set(yticks=yy, yticklabels=labels, ylim=(len(keys)-.5,-.5), xlabel='验证损失' if j==0 else '验证准确率（%）')
            if (i,j)==(0,0): ax.set_xscale('log')
            title = ('全部策略' if i==0 else '仅调度策略')+' · '+('损失' if j==0 else '准确率')
            panel(ax, title+('（对数轴）' if (i,j)==(0,0) else ''))
    fig.legend(handles=[Line2D([], [], linestyle='none', marker='o', color=c, label=f'种子 {s}') for s,c in zip(SEEDS,SEED_COL)],
               ncol=5, loc='center', bbox_to_anchor=(.52,.827))
    finish(fig, out, '04_seed_distribution')

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.1))
    fig.subplots_adjust(left=.10, right=.96, top=.76, bottom=.12, wspace=.27, hspace=.50)
    header(fig, 5, '种子 42 双轨误差：标准轨 B 减自主轨 A', '蓝色表示负差，红色表示正差，不代表统一的好坏方向。色标在零附近线性、远端对数；损失为原单位，准确率为百分点。')
    for ax, m, title in zip(axs.flat, ('loss','val_loss','accuracy','val_accuracy'),
                            ('训练损失差', '验证损失差', '训练准确率差（百分点）', '验证准确率差（百分点）')):
        keys = (*FIXED,'S01','S02')
        mat = np.array([[float(r['delta_'+m]) for r in diffs if r['strategy']==k] for k in keys])*(100 if 'accuracy' in m else 1)
        t = .05 if 'accuracy' in m else .001
        lim = max(t*2, np.abs(mat).max()); im=ax.imshow(mat, cmap='RdBu_r', norm=SymLogNorm(t,vmin=-lim,vmax=lim),
                                                        aspect='auto', interpolation='none')
        ax.set(xticks=np.arange(10), xticklabels=T, yticks=np.arange(7), yticklabels=keys, xlabel='训练轮次')
        ax.set_title(title, loc='left', fontsize=11, fontweight='bold'); ax.tick_params(length=0, pad=4)
        bars = fig.colorbar(im, ax=ax, fraction=.042, pad=.025); ticks=[-lim,-t,0,t,lim]
        bars.set_ticks(ticks, labels=[f'{x:.2g}' for x in ticks]); bars.ax.minorticks_off()
    finish(fig, out, '05_dual_error')
