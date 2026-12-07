"""Report only measured nodes from completed Track A runs. No ML runtime required."""
from collections import defaultdict

from records import HERE, checked, digest, git_commit, new_dir, read_json, rows, save_json, table
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, PercentFormatter

AXES = {'epoch': 'Epoch (samples / training-set size)', 'step': 'Adam updates',
        'processed_samples': 'Processed training samples', 'train_seconds': 'Cumulative training time (s)'}
COLORS = ('#705187', '#425991', '#297FA8', '#177E75', '#65752C', '#AD6829', '#AD494F', '#555555')
MARKS = ('o', 's', '^', 'D', 'v', 'P', 'X', 'h')
BATCH_COLORS = {b: i for i, b in enumerate((16, 32, 64, 128, 256, 512, 1024))}
METRICS = (('loss', 'Training loss'), ('val_loss', 'Validation loss'),
           ('accuracy', 'Training accuracy'), ('val_accuracy', 'Validation accuracy'))


def collect(sessions):
    groups = defaultdict(dict)
    sources = []
    data_name = None
    split = None
    root = sessions[0].resolve().parents[1]
    for session in sessions:
        session = session.resolve(strict=True)
        if session.parents[1] != root:
            raise ValueError('Selections must belong to the same run pool')
        manifest = read_json(session/'selection.json')
        integrity = session/'integrity.json'
        if (manifest['state'] != 'complete' or (session/'COMPLETE').read_text().strip() != digest(integrity)
            or read_json(integrity).get('selection.json') != digest(session/'selection.json')):
            raise ValueError(f'Incomplete or changed selection: {session}')
        if data_name is not None and data_name != manifest['dataset']:
            raise ValueError('Different datasets in one figure set')
        data_name = manifest['dataset']
        for entry in manifest['entries']:
            matrix, label = entry['label'].split('/')
            folder = root/'cases'/entry['case_directory']
            record = checked(folder, entry['protocol_sha256'])
            cfg = read_json(folder/'config.json')
            if split is not None and split != cfg['data']:
                raise ValueError('Dataset or split differs between selections')
            split = cfg['data']
            group = groups[matrix]
            if label in group and group[label]['key'] != entry['protocol_sha256']:
                raise ValueError(f"Conflicting protocols for {entry['label']}; plot these selections separately")
            group[label] = dict(key=entry['protocol_sha256'], result=record, folder=folder, config=cfg,
                                history=rows(folder/'history.csv'), passes=rows(folder/'passes.csv'))
            sources.append(dict(session=session.name, **entry))
    return root, data_name, groups, sources


def style(label, index):
    suffix = label.rsplit('-', 1)[-1]
    if suffix.startswith('B') and suffix[1:].isdigit():
        index = BATCH_COLORS.get(int(suffix[1:]), index)
    return COLORS[index % len(COLORS)], MARKS[index % len(MARKS)]


def history_figure(group, axis):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.6), layout='constrained', sharex=True)
    for ax, (metric, title) in zip(axes.flat, METRICS):
        for i, (label, case) in enumerate(group.items()):
            h = case['history']
            color, mark = style(label, i)
            ax.plot([float(r[axis]) for r in h], [float(r[metric]) for r in h],
                    color=color, marker=mark, ms=3.8, lw=1.2, label=label)
        ax.set_title(title, loc='left')
        ax.grid(alpha=.2)
        if metric.endswith('accuracy'):
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            lo, hi = ax.get_ylim()
            ax.set_ylim(max(0, lo), min(1, hi))
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=axis in ('step', 'processed_samples')))
    for ax in axes[-1]:
        ax.set_xlabel(AXES[axis])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=min(7, len(labels)), frameon=False)
    return fig


def budget_figure(group):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.6), layout='constrained', sharey=True)
    labels = list(group)
    y = np.arange(len(labels))
    colors = [style(label, i)[0] for i, label in enumerate(labels)]
    finals = [c['result']['final'] for c in group.values()]
    for ax, metric, title in zip(axes[:2], ('samples_per_second', 'updates_per_second'),
                                 ('Samples / training second', 'Updates / training second')):
        ax.barh(y, [r[metric] for r in finals], color=colors)
        ax.set_title(title, loc='left', fontsize=11)
    left = np.zeros(len(y))
    for k, label, color in [('train_seconds', 'Train', '#297FA8'), ('validation_seconds', 'Validation', '#DD9958'),
                            ('diagnostic_seconds', 'Probe', '#775E86')]:
        values = [r[k] for r in finals]
        axes[2].barh(y, values, left=left, label=label, color=color)
        left += values
    axes[2].set_title('Measured time (s)', loc='left', fontsize=11)
    axes[2].legend(loc='best', fontsize=8)
    axes[0].set_yticks(y, labels=labels)
    for ax in axes:
        ax.set_ylim(len(y)-.35, -.65)
        ax.grid(axis='x', alpha=.2)
    return fig


def schedule_figure(group):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), layout='constrained')
    for i, (label, case) in enumerate(group.items()):
        for ax, field, title in zip(axes, ('learning_rate', 'batch_size', 'last_step'),
                                    ('Adam learning rate', 'Configured batch size', 'Cumulative updates')):
            h = case['passes']
            ax.plot([int(r['traversal']) for r in h], [float(r[field]) for r in h], linestyle='none',
                    ms=6+i, marker=MARKS[i%8], mfc='none', color=COLORS[i%8], label=label)
            ax.set(xlabel='Epoch', title=title)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=4, frameon=False)
    return fig


def probe_figures(group):
    # One architecture per row; compare shared scales. A point is one actual layer observation.
    items = list(group.items())
    all_rows = [r for _, case in items for r in rows(case['folder']/'diagnostics.csv')]
    max_rms = max(float(r['gradient_rms']) for r in all_rows)
    viridis = mpl.colormaps['viridis']
    for start in range(0, len(items), 3):
        page = items[start:start+3]
        fig, axes = plt.subplots(len(page), 2, figsize=(10.3, 1.9+2.0*len(page)), squeeze=False, layout='constrained')
        for pair, (label, case) in zip(axes, page):
            d = rows(case['folder']/'diagnostics.csv')
            epochs = [float(r['epoch']) for r in d]
            layers = [int(r['layer']) for r in d]
            for ax, field, vmax, title in zip(pair, ('gradient_rms', 'relu_zero_fraction'),
                                             (max(max_rms, 1e-12), 1.), ('Gradient RMS', 'Zero fraction')):
                sc = ax.scatter(epochs, layers, c=[float(r[field]) for r in d], s=58, marker='s', cmap=viridis, vmin=0, vmax=vmax)
                bar = fig.colorbar(sc, ax=ax, shrink=.84)
                bar.solids.set_rasterized(False)  # Keep the color scale vector in PDF too.
                ax.set(xlabel='Epoch', ylabel='Hidden layer', yticks=sorted(set(layers)),
                       title=f"{label}  |  {title}")
                ax.set_ylim(.4, max(layers)+.6)
        yield f'probes_{start//3+1}', fig


def save_page(out, pdf, dataset, title, stem, fig):
    names = {'history_epoch': 'Curves by epoch', 'history_step': 'Curves by update',
             'history_processed_samples': 'Curves by processed samples', 'history_train_seconds': 'Curves by training time',
             'efficiency': 'Throughput and time', 'schedule': 'Applied training schedule', 'paired': 'Final measured validation'}
    heading = names.get(stem, 'Layer observations · '+stem.rsplit('_', 1)[-1])
    fig.suptitle(f'{dataset}  |  {title}  |  {heading}', fontsize=13, fontweight='bold')
    fig.savefig(out/f'{title}_{stem}.png', dpi=300)
    pdf.savefig(fig)
    plt.close(fig)


def render(sessions):
    root, dataset, groups, sources = collect(sessions)
    out = new_dir(root/'reports', 'figures_')
    save_json(out/'sources.json', dict(dataset=dataset, entries=sources, plot_sha256=digest(HERE/'plots.py'),
                                      matplotlib=mpl.__version__, numpy=np.__version__, git_commit=git_commit()))
    mpl.rcParams.update({'pdf.fonttype': 42, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    with table(out/'comparison.csv') as summary, PdfPages(out/'atlas.pdf') as pdf:
        for matrix, group in groups.items():
            for label, c in group.items():
                r = c['result']
                record = dict(matrix=matrix, label=label, source_case=r['source_case'], source_directory=c['folder'].name,
                              hidden='x'.join(map(str,r['hidden'])), trainable_parameters=r['trainable_parameters'])
                for k in ('loss','accuracy','val_loss','val_accuracy','epoch','step','processed_samples','completed_passes',
                          'samples_in_partial_pass','train_seconds','validation_seconds','diagnostic_seconds','samples_per_second','updates_per_second'):
                    record[k] = r['final'][k]
                for field in ('val_accuracy','val_loss'):
                    best = r['best_'+field]
                    record['best_'+field] = best[field]
                    for k in ('epoch','step','processed_samples'):
                        record['best_'+field+'_'+k] = best[k]
                summary(record)
            panels = [(matrix, group)]
            if matrix == 'E02-03A':
                panels = [(f'{matrix}_{kind}', {k:v for k,v in group.items() if k.startswith(kind+'-')})
                          for kind in ('fixed', 'scaled')]
            for title, panel in panels:
                if not panel:
                    continue
                for axis in AXES:
                    save_page(out, pdf, dataset, title, 'history_'+axis, history_figure(panel, axis))
                save_page(out, pdf, dataset, title, 'efficiency', budget_figure(panel))
                if matrix == 'E02-03B':
                    save_page(out, pdf, dataset, title, 'schedule', schedule_figure(panel))
                if matrix.startswith('E03'):
                    for stem, fig in probe_figures(panel):
                        save_page(out, pdf, dataset, title, stem, fig)
            if matrix == 'E02-03A' and len(panels[0][1]) and len(panels[1][1]):
                fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout='constrained')
                for ax, (metric, name) in zip(axes, (METRICS[1], METRICS[3])):
                    for i, (kind, panel) in enumerate(panels):
                        series = sorted((int(k.split('-B')[1]), c['result']['final'][metric]) for k,c in panel.items())
                        ax.plot(*zip(*series), color=COLORS[i], marker=MARKS[i], ms=8-3*i, mfc='none', lw=1, label=kind.split('_')[-1])
                    ticks = sorted({int(k.split('-B')[1]) for k in group})
                    ax.set_xscale('log', base=2)
                    ax.set_xticks(ticks, labels=ticks)
                    ax.set(title=name, xlabel='Batch size')
                    ax.grid(alpha=.2)
                    ax.legend()
                axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
                lo, hi = axes[1].get_ylim()
                axes[1].set_ylim(max(0, lo), min(1, hi))
                save_page(out, pdf, dataset, matrix, 'paired', fig)
    return out
