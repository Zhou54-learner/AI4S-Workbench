"""Rebuild E01 tables and figures from a finished run; never overwrite an archive."""

import argparse
import itertools
import json
import tempfile
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from compare_tracks import HERE, METRICS, compare_seed42, read_rows, write_rows

SEEDS = (42, 43, 44, 45, 46)
FIXED = {"F1": 1e-5, "F2": 1e-4, "F3": 1e-3, "F4": 1e-2, "F5": 1e-1}
STRATEGIES = (*FIXED, "S01", "S02", "S03", "S04")


def validate(run):
    meta = json.loads((run / 'environment.json').read_text(encoding='utf8'))
    assert meta['seeds'] == list(SEEDS) and meta['strategies'] == list(STRATEGIES)
    assert (meta['split_seed'], meta['train_n'], meta['validation_n']) == (42, 54000, 6000)
    # Independent reconstruction from the reference split, hashing original row IDs as little-endian int32.
    import hashlib
    perm = np.random.default_rng(42).permutation(60000).astype('<i4')
    for part, ids in [('train', perm[:54000]), ('val', perm[54000:])]:
        assert hashlib.sha256(ids.tobytes()).hexdigest() == meta[part + '_indices_sha256_le_i32']
    groups = {(s, k): [] for s in SEEDS for k in STRATEGIES}
    for r in read_rows(run / 'epochs.csv'):
        for m in (*METRICS, 'learning_rate', 'train_seconds', 'epoch_seconds'):
            r[m] = float(r[m])
            assert np.isfinite(r[m]), f'Non-finite {m}: seed={r["seed"]} {r["strategy"]} epoch={r["epoch"]}; retain raw run'
        for m in ('epoch', 'seed', 'adam_iterations'):
            r[m] = int(r[m])
        assert 0 <= r['accuracy'] <= 1 and 0 <= r['val_accuracy'] <= 1
        assert 0 < r['train_seconds'] <= r['epoch_seconds'] and r['adam_iterations'] == 422*r['epoch']
        groups[r['seed'], r['strategy']].append(r)
    init_by_seed, order_by_seed = [], []
    for seed in SEEDS:
        ref = groups[seed, 'F1']
        assert len({r['init_sha256'] for r in ref}) == 1
        init_by_seed.append(ref[0]['init_sha256'])
        order_by_seed.append(tuple(r['order_sha256'] for r in ref))
        for key in STRATEGIES:
            rows = groups[seed, key]
            assert [r['epoch'] for r in rows] == list(range(1, 11)), (seed, key)
            best, wait, rate = float('inf'), 0, float(np.float32(0.01))
            for r, base in zip(rows, ref, strict=True):
                assert (r['init_sha256'], r['order_sha256']) == (base['init_sha256'], base['order_sha256'])
                e = r['epoch']
                if key in FIXED:
                    expected = FIXED[key]
                elif key == 'S02':
                    expected = rate  # consult only PAST validation losses for this epoch
                    if r['val_loss'] < best - 0.001:
                        best, wait = r['val_loss'], 0
                    else:
                        wait += 1
                        if wait >= 2 and rate > np.float32(0.0001):
                            rate, wait = float(np.float32(max(0.0001, rate*0.1))), 0
                else:
                    last_high = 5 if key == 'S03' else 3
                    expected = 0.01 if e <= last_high else 0.0001 if key == 'S04' and e == 10 else 0.001
                assert r['learning_rate'] == float(np.float32(expected)), (seed, key, e, expected, r['learning_rate'])
    assert len(set(init_by_seed)) == len(SEEDS) == len(set(order_by_seed))
    return groups


def summarize(groups, out):
    runs = {}
    for (s, key), rows in groups.items():
        end = rows[-1]
        lo = min(rows, key=lambda r: r['val_loss'])  # first epoch wins ties
        hi = max(rows, key=lambda r: r['val_accuracy'])
        runs[s, key] = dict(seed=s, strategy=key, **{'final_'+m: end[m] for m in METRICS},
                            best_val_loss=lo['val_loss'], best_val_loss_epoch=lo['epoch'],
                            best_val_accuracy=hi['val_accuracy'], best_val_accuracy_epoch=hi['epoch'],
                            train_seconds=sum(r['train_seconds'] for r in rows),
                            epoch_seconds=sum(r['epoch_seconds'] for r in rows))
    write_rows(out/'per_run.csv', list(runs.values()))
    stats = []
    for k in STRATEGIES:
        rec = dict(strategy=k, n=len(SEEDS))
        for m in runs[42, k]:
            if m in ('strategy', 'seed'):
                continue
            values = [runs[s, k][m] for s in SEEDS]
            rec.update({m+'_mean': mean(values), m+'_sd': stdev(values)})
        stats.append(rec)
    write_rows(out/'by_strategy.csv', stats)
    # All 36 unordered pairs. Subtract reference from candidate WITHIN seed before taking statistics.
    pairs, contrasts = [], []
    for a, b in itertools.combinations(STRATEGIES, 2):
        sub = []
        for s in SEEDS:
            x, y = runs[s, a], runs[s, b]
            row = dict(reference=a, candidate=b, seed=s)
            for m in ('final_val_loss', 'final_val_accuracy', 'best_val_loss', 'best_val_accuracy'):
                acc = 'accuracy' in m
                row['delta_' + m + ('_pp' if acc else '')] = (y[m]-x[m])*(100 if acc else 1)
            sub.append(row)
        pairs.extend(sub)
        rec = dict(reference=a, candidate=b, n=len(SEEDS))
        for m in sub[0]:
            if not m.startswith('delta_'):
                continue
            d = [r[m] for r in sub]
            rec.update({m+'_mean': mean(d), m+'_sd': stdev(d)})
            if m.startswith('delta_final'):
                rec.update({m+'_wins': sum(v > 0 if 'accuracy' in m else v < 0 for v in d),
                            m+'_ties': d.count(0.0)})
        contrasts.append(rec)
    write_rows(out/'paired_by_seed.csv', pairs)
    write_rows(out/'paired_summary.csv', contrasts)


def dual_summary(diffs, out):
    summary = []
    for key in (*FIXED, 'S01', 'S02'):
        rows = [r for r in diffs if r['strategy'] == key]
        end = rows[-1]
        d = dict(strategy=key, source_run=end['source_run'])
        for m in (*METRICS, 'learning_rate'):
            for side in ('a', 'b', 'delta'):
                d[f'final_{side}_{m}'] = end[f'{side}_{m}']
            deltas = [float(r[f'delta_{m}']) for r in rows if r[f'delta_{m}'] != '']
            d['n_compared_'+m] = len(deltas)
            d['max_abs_delta_'+m] = max(map(abs, deltas)) if deltas else None
        summary.append(d)
    write_rows(out/'dual_summary.csv', summary)



def compare_diagnostics(groups, compat, repeat, out):
    if compat:
        runs = read_rows(compat/'compatibility_epochs.csv')
        checks = read_rows(compat/'compatibility_checks.csv')
        assert len(runs) == 80 and len(checks) == 8
        expected = {('original_defaults', k) for k in (*FIXED, 'S01', 'S02')} | {('plain_opdet','F5')}
        assert {(r['variant'],r['strategy']) for r in checks} == expected
        summary = []
        for check in checks:
            v, k = check['variant'], check['strategy']
            rows = [r for r in runs if r['variant']==v and r['strategy']==k]
            assert [int(r['epoch']) for r in rows] == list(range(1,11)) and all(r['seed']=='42' for r in rows)
            ref = groups[42,k]
            diff = {m: [float(r[m])-b[m] for r,b in zip(rows,ref,strict=True)] for m in METRICS}
            summary.append(dict(variant=v, strategy=k, seed=42, replay_csv_equals_a=check['csv_byte_equal'],
                                metrics_equal_to_b=sum(d==0 for ds in diff.values() for d in ds), compared_metrics=40,
                                **{'max_abs_delta_b_'+m: max(map(abs,ds)) for m,ds in diff.items()}))
        write_rows(out/'compatibility_vs_standard.csv', summary)
    if repeat:
        meta = json.loads((repeat/'environment.json').read_text(encoding='utf8'))
        assert meta['seeds'] == [42] and meta['strategies'] == list(STRATEGIES)
        rows = read_rows(repeat/'epochs.csv')
        assert len(rows) == 90
        summary = []
        for k in STRATEGIES:
            rr = [r for r in rows if r['strategy']==k]
            assert [int(r['epoch']) for r in rr] == list(range(1,11)) and all(r['seed']=='42' for r in rr)
            pairs = list(zip(rr,groups[42,k],strict=True))
            delta = {m: [float(r[m])-b[m] for r,b in pairs] for m in METRICS}
            summary.append(dict(seed=42, strategy=k, metrics_equal=sum(d==0 for ds in delta.values() for d in ds),
                                compared_metrics=40, lr_equal_epochs=sum(float(r['learning_rate'])==b['learning_rate'] for r,b in pairs),
                                init_equal=all(r['init_sha256']==b['init_sha256'] for r,b in pairs),
                                order_equal_epochs=sum(r['order_sha256']==b['order_sha256'] for r,b in pairs),
                                steps_equal_epochs=sum(int(r['adam_iterations'])==b['adam_iterations'] for r,b in pairs),
                                **{'max_abs_delta_'+m: max(map(abs,ds)) for m,ds in delta.items()}))
        write_rows(out/'repeat42_check.csv', summary)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Raw run directory or reviewed results directory')
    parser.add_argument('--compat', type=Path, help='Optional isolated original-script compatibility run')
    parser.add_argument('--repeat42', type=Path, help='Optional second standard seed-42 run')
    args = parser.parse_args()
    groups = validate(args.run)
    cache = HERE / 'runs'
    cache.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='analysis_', dir=cache))
    compare_seed42(args.run/'epochs.csv', out/'dual_track.csv')
    diffs = read_rows(out/'dual_track.csv')
    assert diffs == read_rows(args.run/'dual_track.csv'), 'Seed-42 comparison changed after the first phase'
    summarize(groups, out)
    dual_summary(diffs, out)
    compat = args.compat or (args.run/'compatibility' if (args.run/'compatibility').is_dir() else None)
    repeat = args.repeat42 or (args.run/'repeat42' if (args.run/'repeat42').is_dir() else None)
    compare_diagnostics(groups, compat, repeat, out)
    from plots import draw
    draw(groups, diffs, out)
    print('Validated 450 epochs / 45 runs / 5 seeds / 36 paired contrasts. Analysis directory:', out)


if __name__ == '__main__':
    main()
