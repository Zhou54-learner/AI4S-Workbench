"""Read-only secondary analysis of the frozen MNIST Track A run, or redraw from exported tables."""
import argparse
import os
import platform
from collections import defaultdict
from pathlib import Path

from evidence import (HERE, ROOT, BASE, SESSION, ORIGINAL, GN_RAW, GN_VIZ, FLOOR, csv_in, csv_out,
                      json_out, js, numeric, rel, sha, snapshot, reconcile, gn01, require, safe_ratio)

os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.venv/.matplotlib'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from style import configure
from tables import calculate, write_tables, write_report
from performance import main_pages
from diagnostic_plots import diagnostic_pages

CAPTIONS=[
 ('GN01 梯度噪声','由冻结模型 7×100 次既有测量汇成 RMSE。左图显示实测与未强制过锚点的拟合；右图与正式 GN01 的第 6 页同口径，对锚定 B⁻¹ᐟ² 参考求相对偏离。','gn01_rmse.csv'),
 ('固定轮数 / 固定步数','每个 B 最后一个验证节点，同一指标共用坐标。两条曲线使用相同划分，但固定步数并不固定样本数。','validation_nodes_49.csv'),
 ('样本吞吐与成本','七个 B 同时比较张次/训练秒、实际更新、训练秒及其对应的最终验证表现。带编号散点不作耗时曲线插值。','validation_nodes_49.csv'),
 ('学习率配对','固定 LR=0.001 对比 0.001×B/128；10 轮，无预热。所有差值为 scaled − fixed。下排的零线是方向界限。','linear_pairs.csv'),
 ('三种调度','验证轨迹的圈标为实测最低损失。下表区分最终准确率、最终损失、最低损失及成本。','validation_nodes_49.csv'),
 ('网络宽度','相同宽度的两层 MLP；五组均为 10 轮与 4,220 步。参数、时间、最终准确率以及最佳/最终损失分轴显示。','validation_nodes_49.csv'),
 ('网络深度','完整呈现 D1、2、3、4、6、8 的训练与验证轨迹，末段放大 D4、D6、D8；不把局部回升解释为持续发散。','history_unique.csv'),
 ('固定 192 单元','每种结构一行，将实际参数与训练/验证准确率和损失、耗时对齐；额外基线以底色区分。','fixed192.csv'),
 ('联合 RMS 热图','正值共用 LogNorm。每格只表示实测层和轮；精确零值为白底 ×，不使用正数下限替代零。','diagnostics_layers.csv'),
 ('三个轮次的层剖面','按 E1/E5/E10 和三种结构矩阵排成九格；从输入侧开始编号，九格的 RMS 纵轴相同。','diagnostics_layer_summary.csv'),
 ('首层 / 末隐藏层','分母为零或 ≤1e−12 时不计算比值。单层为自身对照；来源重叠不是重复实验。','diagnostics_ratios.csv'),
 ('ReLU 零激活','17 个独立结构、58 条层轨迹；W128 与 D2 共一面板。每个数据点是固定 256 张探针图像上的零输出比例。','diagnostics_layers.csv'),
 ('kernel 与 bias','按结构、轮次、层分别绘制两种 RMS；共享正值对数范围。原始分量、联合值、坐标数均在逐层长表。','diagnostics_layers.csv')]


def new_destination(path, archive=None):
    dest = path.resolve()
    protected = [BASE/'runs', BASE/'assets', BASE/'e02-e03-track-a', BASE/'e02-gn01', ROOT/'experiments']
    if archive is not None:
        protected.extend([archive.resolve(), HERE/'results'])
    require(not any(dest.is_relative_to(p) for p in protected), 'Choose a destination outside original or archived inputs')
    require(not dest.exists(), 'Choose a new, unused output directory')
    return dest


def draw(archive, dest):
    """The only inputs used to draw the atlas are the published numerical tables."""
    def rows(name, numbers):
        records = csv_in(archive/'tables'/(name+'.csv'))
        for row in records:
            row.update(numeric({k: row[k] for k in numbers.split() if row[k] != ''}))
        return records

    finals = rows('validation_nodes_49', 'parameters step val_accuracy val_loss best_epoch best_val_loss samples_per_second train_seconds accuracy loss')
    histories = defaultdict(list)
    for row in rows('history_unique', 'epoch loss val_loss val_accuracy'):
        histories[row['case_directory']].append(row)
    data = dict(finals=finals, cases={k: {'history': h} for k, h in histories.items()},
                diagnostics=rows('diagnostics_layers', 'epoch depth layer gradient_rms kernel_rms bias_rms relu_zero_fraction'),
                ratios=rows('diagnostics_ratios', 'epoch first_over_last'))
    stats = dict(final={r['label']: r for r in finals},
                 pairs=rows('linear_pairs','fixed_accuracy scaled_accuracy fixed_loss scaled_loss accuracy_delta_pp loss_delta'))
    fit = js(archive/'tables/gn01_fit.json')
    gn = csv_in(archive/'tables/gn01_rmse.csv')
    font = configure()
    png = dest/'figures'; png.mkdir()
    names = []
    metadata = {'Title': 'MNIST Track A | Budgets, architectures and layer diagnostics',
                'Author': 'AI4S Workbench', 'CreationDate': None, 'ModDate': None}
    with PdfPages(dest/'track_a_atlas.pdf', metadata=metadata) as pdf:
        for pages in (main_pages(data, stats, fit, gn), diagnostic_pages(data)):
            for stem, fig in pages:
                fig.savefig(png/f'{stem}.png', dpi=300)
                pdf.savefig(fig); plt.close(fig); names.append(stem)
    require(len(names)==len(CAPTIONS)==13, 'Expected 13 pages')
    return names, font


def figure_guide(dest, names):
    desc = ['# 图表说明与来源', '', '[打开 13 页矢量图册](track_a_atlas.pdf) · [数值复核与边界](AUDIT.md) · [完整分层数据](tables/diagnostics_layers.csv)', '',
            '| 页 | 科学问题与读图方式 | 核对数据 |', '|---:|---|---|']
    for i, ((title, caption, table), stem) in enumerate(zip(CAPTIONS, names, strict=True), 1):
        desc.append(f'| {i} | [**{title}**](figures/{stem}.png)：{caption} | [{table}](tables/{table}) |')
    desc += ['', '## 数据口径', '',
             '- 时间仅为实测训练秒，不含验证或诊断。训练 loss/accuracy 是上一个观察窗口内、按样本数加权的更新前预测；验证使用每个节点更新后的全部 6,000 个验证样本。',
             '- E02-02 每 422 次实际更新观察一次；其余按轮末观察，各组均有 10 个验证点。连续线只连接已有观测。热图的行表示离散隐藏层，不进行平滑或插值；结构块之间的留白是分隔线，不是零观测。',
             '- CSV 中的 accuracy 与零激活比例是 0–1；图与审阅表显示为百分数。`*_pp` 与 `accuracy_change_pp` 是百分点。`gradient_rms` 为 kernel+bias 的按坐标加权 RMS；层号从输入侧的 1 起。',
             '- 可用 [49 个标签的来源](tables/label_sources.csv) 回查原 `history.csv`、`diagnostics.csv`。关键表不依赖原模型即可复核。详见[输入清单](input_sha256.csv)及[运行核验记录](verification.json)。']
    (dest/'FIGURES.md').write_text('\n'.join(desc)+'\n', encoding='utf-8', newline='\n')


def build(dest):
    dest = new_destination(dest)
    d = reconcile(); v = calculate(d); fit, gn = gn01()
    dest.mkdir(parents=True, exist_ok=False)
    tabs = write_tables(dest, d, v, fit, gn)
    write_report(dest, d, v, fit)
    csv_out(dest/'input_sha256.csv', [dict(path=n, sha256=k) for n, k in d['snapshot'].items()])
    names, font = draw(dest, dest)
    figure_guide(dest, names)
    after = snapshot(d['entries'])
    require(after==d['snapshot'], 'An input changed during postprocessing')
    require(safe_ratio(1,0)==('','zero') and safe_ratio(1,FLOOR)==('','near_zero') and safe_ratio(0,1)==(0,'ok'), 'Ratio boundary cases')
    artifacts = {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    json_out(dest/'verification.json', dict(
        dataset='MNIST', data=d['data'], selection=rel(SESSION/'selection.json'), comparison=rel(ORIGINAL/'comparison.csv'),
        original_atlas=rel(ORIGINAL/'atlas.pdf'), original_page_count=49, archived_gn01_page6=rel(GN_VIZ/'report/E02-GN01_figures.pdf'),
        gn01_fit=rel(GN_RAW/'figures/rmse_fit.json'), git_training_commit=js(SESSION/'selection.json')['git_commit'],
        label_count=49, trained=37, reused=12, validation_nodes_unique=370,
        probe_architectures=17, probe_layers=58, probe_sha256=d['probe_sha'], first_last_denominator_floor=FLOOR,
        ratio_flags=sum(r['denominator_status']!='ok' for r in d['ratios']),
        zero_rms_counts={k:sum(r[k]==0 for r in d['diagnostics']) for k in ('gradient_rms','kernel_rms','bias_rms')},
        tables={name:len(records) for name,records in tabs.items()}, source_files_unchanged=len(after),
        checks=['session and 37 case seals incl. final checkpoint bytes; no model loaded',
                '49 requested configs and effective runtime keys','actual pass/step budgets/ordered validation nodes',
                'comparison vs raw histories; earliest discrete minima and final','effective trainable parameters including biases',
                '370 rows both throughput definitions', '256 original probe IDs reconstructed and compared across 17 runs',
                '580 joint RMS from component counts; ReLU zero counts integral', 'GN01 700 draws to RMSE and OLS; archived material hashes',
                'input SHA-256 before/after identical; denominator boundary cases'],
        python=platform.python_version(), numpy=np.__version__, matplotlib=mpl.__version__, font=font, figure_count=len(names), png_dpi=300,
        analysis_source_sha256={p.name:sha(p) for p in sorted(HERE.glob('*.py'))}, artifact_sha256=artifacts))
    print(f'{len(names)} pages; {len(after)} input hashes unchanged; {dest}')


def redraw(archive, dest):
    dest = new_destination(dest, archive)
    checks = js(archive/'verification.json')['artifact_sha256']
    for name in ('history_unique.csv','validation_nodes_49.csv','linear_pairs.csv','diagnostics_layers.csv',
                 'diagnostics_ratios.csv','gn01_fit.json','gn01_rmse.csv'):
        relname = 'tables/' + name
        require(sha(archive/relname)==checks[relname], 'Archived table differs: '+name)
    dest.mkdir(parents=True, exist_ok=False)
    names, _ = draw(archive, dest)
    files = ['track_a_atlas.pdf', *[f'figures/{name}.png' for name in names]]
    same = {name:sha(dest/name)==checks[name] for name in files}
    json_out(dest/'redraw.json', dict(source='exported tables only', matches_archived_bytes=same))
    print(f'{len(names)} pages redrawn; {sum(same.values())}/{len(files)} artifacts byte-identical; {dest}')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('destination', type=Path, help='new, unused output directory')
    ap.add_argument('--from-tables', type=Path, metavar='RESULTS', help='redraw only; no access to the original run is needed')
    args = ap.parse_args()
    if args.from_tables:
        redraw(args.from_tables, args.destination)
    else:
        build(args.destination)
