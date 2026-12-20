"""Run synthetic controls first; --check-only stops before the three E05 groups."""
import argparse
from datetime import datetime, timezone
import traceback

from measure import (HERE, E04, CASES, LABELS, SEEDS, STEPS, PROBE_FILE_SHA, records, settings,
                     run_case, check_adam, variables, require)
from engine import train_case
from protocol import param_count
from run_matrix import environment, orders
from audit import save_csv
import trajectories
import numpy as np


def reference():
    old = E04/'results'
    info = records.read_json(old/'verification.json')
    hashes = {k: info['audited_files_sha256'][k] for k in ('configuration.json', 'tables/summary.csv',
              'tables/history.csv', 'tables/probe_states.csv', 'tables/diagnostics_layers.csv', 'tables/run_sources.csv')}
    for name, sha in hashes.items():
        require(records.digest(old/name) == sha, f'Changed E04 input: {name}')
    cfg = records.read_json(old/'configuration.json')
    require(cfg['settings'] == settings() and cfg['probe_ids_file_sha256'] == PROBE_FILE_SHA and
            all(c in cfg['cases'] for c in CASES.values()), 'E04 protocol')
    return cfg, info, hashes


def synthetic(root):
    # Short final batch, sampled -> unsampled -> sampled transitions, and E0/E1/E2 probes.
    cfg = dict(settings(), epochs=2, batch_size=7, validation_batch_size=4, probe_size=6)
    rng = np.random.default_rng(506)

    def data(n, offset):
        return (rng.random((n,28,28), dtype=np.float32), rng.integers(10, size=n, dtype=np.int32),
                np.arange(offset, offset+n, dtype='<i4'))

    train, valid = data(17, 0), data(9, 20)
    pos = np.random.default_rng(cfg['probe_seed']).choice(17, 6, replace=False)
    np.save(root/'probe.npy', train[2][pos])
    ref = records.digest(root/'probe.npy')
    checks = {}
    for act in ('relu', 'sigmoid'):
        case = dict(group='E04-01', label='mini-'+act, hidden=[7, 4], activation=act, parameters=param_count([7, 4]))
        control, measured = root/f'plain_{act}', root/f'measured_{act}'
        control.mkdir()
        measured.mkdir()
        seq = orders(train[2], cfg)
        plain = train_case(control, case, cfg, train, valid, 'mini', None, seq, ref)
        test = run_case(measured, case, cfg, train, valid, 'mini', seq, ref, (1, 2, 4))
        for k in ('initial_weights_sha256', 'final_weights_sha256', 'final_adam_sha256', 'optimizer_iterations'):
            require(test[k] == plain[k], k)
        for log in ('batches.csv', 'probe_states.csv', 'history.csv'):
            for a, b in zip(records.rows(control/log), records.rows(measured/log), strict=True):
                require(all(a[k] == b[k] for k in a if not k.endswith('_seconds')), f'Miniature A/B {log}')
        opt = records.read_json(measured/'model.json')['optimizer']['config']
        maximum = {'m': 0., 'v': 0., 'w': 0.}
        for t in (1, 2, 4):
            with np.load(measured/f'update_{t:04}.npz') as raw:
                require(raw['t_0'] == t-1 and raw['t_1'] == t, 'Miniature step')
                for name in variables(2):
                    for k, err in check_adam(raw, name, opt).items():
                        maximum[k] = max(maximum[k], err)
                    if t == 2:
                        with np.load(measured/'update_0001.npz') as first:
                            for k in ('w', 'm', 'v'):
                                np.testing.assert_array_equal(first[name+'_'+k+'1'], raw[name+'_'+k+'0'])
        require(test['optimizer_iterations'] == 6 and test['processed_samples'] == 34, 'Miniature counts')
        checks[act] = dict(max_abs=maximum, same_batches_history_probe_states_and_final_hashes=True)
    return dict(state='passed', synthetic_train=17, validation=9, batch_sizes=[7,7,3], epochs=2,
                measured_steps=[1,2,4], control='E04 engine.train_case without update logging', checks=checks)


def run(root, session, check_only):
    old, verify, refs = reference()
    env, base = environment()
    session.update(base_commit=base, environment=env, reference_sha256=refs,
                   source_sha256={f: records.digest(HERE/f) for f in ('measure.py', 'run_e05.py', 'trajectories.py')})
    session['selfcheck'] = synthetic(root)
    print('Synthetic controls passed', flush=True)
    if check_only:
        return
    session['stage'] = 'trajectories'
    tracks, init = trajectories.measure(old['effective_optimizer'])
    save_csv(root/'trajectories.csv', tracks)
    records.save_json(root/'initial_states.json', init)
    session['replay'] = trajectories.replay(tracks, init)
    print('Six trajectories passed', flush=True)
    training, valid, data = records.load_mnist()
    require(data == old['data'], 'Data differ from E04')
    session.update(data=data, settings=settings(), seeds=list(SEEDS), sample_steps=list(STEPS),
                   probe_file_sha256=PROBE_FILE_SHA, entries={}, orders={})
    old_h = records.rows(E04/'results/tables/history.csv')
    old_s = records.rows(E04/'results/tables/probe_states.csv')
    for seed in SEEDS:
        cfg = dict(settings(), seed=seed)
        hashes = orders(training[2], cfg)
        session['orders'][str(seed)] = hashes
        if seed == 42:
            require(hashes == old['ordered_train_ids_sha256_by_epoch'], 'E04 order')
        common = dict(verify['init_sha256_by_depth']) if seed == 42 else {}
        for label in LABELS:
            case = CASES[label]
            depth = str(len(case['hidden']))
            name = f's{seed}_{label}'
            session['stage'] = name
            records.save_json(root/'session.json', session)
            folder = root/'cases'/name
            folder.mkdir(parents=True)
            spec = dict(case=case, settings=cfg, sample_steps=list(STEPS), data=data, orders=hashes,
                        probe_file_sha256=PROBE_FILE_SHA, source_sha256=session['source_sha256'])
            records.save_json(folder/'config.json', spec)
            key = records.json_hash(spec)
            result = run_case(folder, case, cfg, training, valid, key, hashes, PROBE_FILE_SHA, STEPS, common.get(depth))
            common[depth] = result['initial_weights_sha256']
            require(result['optimizer_iterations'] == 4220 and result['processed_samples'] == 540000, 'Budget')
            records.seal(folder)
            session['entries'][name] = dict(protocol_sha256=key, integrity_sha256=records.digest(folder/'integrity.json'))
            if seed == 42:
                for table, source, keys in [('history', old_h, ('val_loss','val_accuracy','ordered_train_ids_sha256')),
                                           ('probe_states', old_s, ('weights_after','adam_after'))]:
                    refs = [r for r in source if r['case'] == 'E04-01/'+label]
                    for a, b in zip(records.rows(folder/(table+'.csv')), refs, strict=True):
                        require(all(a[k] == b[k] for k in keys), f'Inspect E04 difference: {label}, {table} E{a["epoch"]}')
                print('E04 history and states identical:', label, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = records.new_dir(HERE/'runs', 'check_' if args.check_only else 'e05_')
    print('Session:', root, flush=True)
    session = dict(state='running', stage='synthetic', started_utc=datetime.now(timezone.utc).isoformat(), failures=[])
    try:
        run(root, session, args.check_only)
    except BaseException as exc:
        session['state'] = 'failed'
        session['failures'].append(dict(stage=session['stage'], error=type(exc).__name__, detail=str(exc)))
        records.save_json(root/'session.json', session)
        (root/'traceback.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    session.update(state='complete', stage='synthetic' if args.check_only else 'all',
                   finished_utc=datetime.now(timezone.utc).isoformat())
    records.save_json(root/'session.json', session)
    records.seal(root)
    print('Complete:', root)


if __name__ == '__main__':
    main()
