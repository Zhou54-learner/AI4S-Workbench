"""Read sealed E05 evidence, independently replay updates and write fresh, lightweight tables."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from measure import (HERE, E04, CASES, LABELS, SEEDS, STEPS, PROBE_FILE_SHA, records, settings,
                     check_adam, variables, require)
from run_e05 import reference
from audit import save_csv, verify_case, verify_checkpoints
from protocol import LEGACY
import trajectories
import numpy as np


def digest_arrays(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f'{a.shape}:{a.dtype.str}:'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def state(data, names, side):
    weights = digest_arrays(data[f'{n}_w{side}'] for n in names)
    slots = [data[f't_{side}'], data['learning_rate'].astype(np.float32)]
    slots.extend(data[f'{n}_{k}{side}'] for n in names for k in 'mv')
    return weights, digest_arrays(slots)


def chain_check(data, x, y):
    """Float64 forward and backward pass for the actual 128 images (D2 sigmoid, step 5)."""
    h = [x.astype(float).reshape(len(y), -1)]
    for layer in ('L1', 'L2', 'out'):
        z = h[-1] @ data[layer+'_kernel_w0'] + data[layer+'_bias_w0']
        if layer != 'out':
            h.append(1/(1+np.exp(-z)))
    e = np.exp(z-z.max(1, keepdims=True))
    p = e/e.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y]).mean()
    np.testing.assert_allclose(loss, data['loss_sum']/len(y), rtol=2e-6)
    dz = (p-np.eye(10)[y])/len(y)
    errors = {}
    for layer in ('out', 'L2', 'L1'):
        activation = h.pop()
        for key, g in [('kernel', activation.T @ dz), ('bias', dz.sum(0))]:
            name = f'{layer}_{key}_g'
            np.testing.assert_allclose(g, data[name], rtol=2e-5, atol=1e-7)
            errors[name] = float(abs(g-data[name]).max())
        if layer != 'L1':
            dz = (dz @ data[layer+'_kernel_w0'].T) * activation * (1-activation)
    return dict(seed=42, case='D2-sigmoid', step=5, numpy_loss=loss, measured_loss=float(data['loss_sum'])/len(y),
                gradient_max_abs=errors, gradient_rtol=2e-5, gradient_atol=1e-7)


def rms(a):
    return float(np.sqrt(np.mean(a.astype(float)**2)))


def layer_metrics(data, layer):
    metrics = {}
    for kind in ('kernel', 'bias'):
        w, after, g = (data[f'{layer}_{kind}_{k}'] for k in ('w0', 'w1', 'g'))
        metrics[kind+'_gradient_rms'] = rms(g)
        metrics[kind+'_delta_rms'] = rms(after.astype(float) - w.astype(float))
        metrics[kind+'_before_rms'] = rms(w)
    base = metrics['kernel_before_rms']
    metrics['kernel_relative'] = metrics['kernel_delta_rms']/base if base else None
    metrics['missing_reason'] = '' if base else 'zero_kernel_before_rms'
    return metrics


def moment_differences(d, name, counts):
    # Separate exact equality from tolerance. Compare two float32 treatments of subnormal increments.
    g, m, observed = (d[name+'_'+k] for k in ('g', 'm0', 'm1'))
    dm = (g-m)*np.float32(.1)
    subnormal = (dm != 0) & (abs(dm) < np.finfo(np.float32).tiny)
    different = observed != (m + dm)
    counts['coordinates'] += int(m.size)
    counts['nonidentical'] += int(np.count_nonzero(different))
    counts['nonidentical_with_zero_gradient_and_subnormal_dm'] += int(np.count_nonzero(
        different & (g == 0) & subnormal & (observed == m)))
    counts['nonidentical_if_subnormal_dm_zeroed'] += int(np.count_nonzero(
        observed != (m + np.where(subnormal, np.float32(0), dm))))


def samples(folder, seed, label, states, tr, training_x, all_y, opt, tables, errors, first_moment):
    depth = len(CASES[label]['hidden'])
    names = variables(depth)
    dims = [784] + [128]*depth + [10]
    rng = np.random.default_rng(seed)
    batches = records.rows(folder/'batches.csv')
    require(sorted(int(p.stem.split('_')[1]) for p in folder.glob('update_*.npz')) == list(STEPS), 'Sampling grid')
    for epoch in range(1, 11):
        order = np.load(folder/f'order_E{epoch:02}.npy')
        np.testing.assert_array_equal(order, tr[rng.permutation(len(tr))])
        previous = (states[epoch-1]['weights_after'], states[epoch-1]['adam_after'])
        for j, start in enumerate(range(0, len(tr), 128)):
            t = (epoch-1)*422 + j + 1
            b, ids = batches[t-1], order[start:start+128]
            require(records.ids_hash(ids) == b['ids_sha256'], 'Batch order')
            if t not in STEPS:
                continue
            with np.load(folder/f'update_{t:04}.npz', allow_pickle=False) as f:
                d = dict(f)
            np.testing.assert_array_equal(d['ids'], ids)
            require(d['epoch'] == epoch and d['t_0'] == t-1 and d['t_1'] == t and len(ids) == 128 and
                    d['learning_rate'] == opt['learning_rate'] and d['loss_sum'] == float(b['loss_sum']) and
                    d['correct'] == int(b['correct']), 'Step-to-batch association')
            require(state(d, names, 0) == previous, f'{folder.name} step {t} model/Adam continuity')
            previous = state(d, names, 1)
            coord = dict(seed=seed, case=label, epoch=epoch, step=t)
            tables['sampled_steps'].append(dict(**coord, samples=len(ids), ids_sha256=b['ids_sha256'],
                                                batch_loss=float(d['loss_sum'])/128, correct=int(d['correct'])))
            for i, name in enumerate(names):
                shape = (dims[i//2],dims[i//2+1]) if i%2 == 0 else (dims[i//2+1],)
                require(d[name+'_g'].shape == shape, name)
                moment_differences(d, name, first_moment)
                for k, err in check_adam(d, name, opt).items():
                    errors[k] = max(errors[k], err)
            for i in range(1, depth+2):
                layer = 'out' if i > depth else f'L{i}'
                role = 'output' if i > depth else 'first' if i == 1 else 'last' if i == depth else 'middle'
                tables['updates'].append(dict(**coord, layer=layer, role=role, **layer_metrics(d, layer)))
            if (seed, label, t) == (42, 'D2-sigmoid', 5):
                x, index = training_x
                errors['independent_backprop'] = chain_check(d, x[index[ids]], all_y[ids])


def compare_e04(folder, label, summary, history, states, probes, tables):
    prefix = 'E04-01/'+label

    def old(name):
        return [r for r in records.rows(E04/f'results/tables/{name}.csv') if r['case'] == prefix]

    ref, = old('summary')
    for k in ('architecture', 'activation', 'depth', 'parameters', 'initial_sha256', 'final_step', 'processed_samples',
              'final_epoch', 'final_val_loss', 'final_val_accuracy', 'best_loss_epoch', 'best_accuracy_epoch',
              'best_val_loss', 'best_val_accuracy'):
        require(str(summary[k]) == ref[k], 'E04 summary '+k)
    for row, recorded in zip(states, old('probe_states'), strict=True):
        require(all(row[k] == recorded[k] for k in row), 'E04 model/Adam state')
    for row, recorded in zip(probes, old('diagnostics_layers'), strict=True):
        require(all(row[k] == recorded[k] for k in ('epoch','step','layer','kernel_rms','bias_rms','gradient_rms')),
                'E04 probe RMS')
    for h, r in zip(history, old('history'), strict=True):
        require(all(h[k] == r[k] for k in h if not k.endswith('_seconds')), 'E04 epoch or budget differs')
        tables['e04_comparison'].append(dict(case=label, epoch=h['epoch'], order_match=h['ordered_train_ids_sha256']==r['ordered_train_ids_sha256'],
            e04_val_loss=r['val_loss'], val_loss_delta=float(h['val_loss'])-float(r['val_loss']),
            e04_val_accuracy=r['val_accuracy'], val_accuracy_delta_pp=100*(float(h['val_accuracy'])-float(r['val_accuracy'])),
            weights_and_adam_match=True))
    # Optional, local sealed sources: verify the mapping before using any historical tensors.
    src, = old('run_sources')
    previous = E04/src['run_directory']
    if not previous.is_dir():
        return 'local E04 directory unavailable; checked archived tables only'
    require(records.digest(previous/'integrity.json') == src['integrity_sha256'], 'Historical seal')
    records.checked(previous, src['protocol_sha256'])
    require(records.read_json(previous/'model.json') == records.read_json(folder/'model.json'), 'Historical model config')
    for b, a in zip(records.rows(previous/'batches.csv'), records.rows(folder/'batches.csv'), strict=True):
        require(all(b[k] == a[k] for k in b), 'Historical training batch')
    for epoch in range(1, 11):
        name = f'validation_E{epoch:02}.npz'
        with np.load(previous/name) as a, np.load(folder/name) as b:
            require(a.files == b.files, 'Historical fields')
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
    return 'sealed E04 model configuration, 4220 batches and all 10 validation arrays identical'


PAIRS = [('D8-relu','D2-relu'), ('D8-sigmoid','D2-sigmoid'), ('D2-sigmoid','D2-relu'), ('D8-sigmoid','D8-relu')]


def pair(tables):
    h = {(r['seed'], r['case'], int(r['epoch'])):r for r in tables['history']}
    u = {(r['seed'], r['case'], r['step'], r['role']):r for r in tables['updates'] if r['role'] != 'middle'}
    for seed in SEEDS:
        for left, right in PAIRS:
            key = dict(seed=seed, left=left, right=right)
            for epoch in range(1,11):
                a, b = h[seed,left,epoch], h[seed,right,epoch]
                require(a['ordered_train_ids_sha256'] == b['ordered_train_ids_sha256'], 'Unpaired order')
                tables['paired_validation'].append(dict(**key, epoch=epoch,
                    val_loss_delta=float(a['val_loss'])-float(b['val_loss']),
                    val_accuracy_delta_pp=100*(float(a['val_accuracy'])-float(b['val_accuracy']))))
            for step in STEPS:
                for role in ('first','last','output'):
                    a, b = u[seed,left,step,role], u[seed,right,step,role]
                    delta = {k+'_diff': a[k]-b[k] if a[k] is not None and b[k] is not None else None
                             for k in a if k.endswith('_rms') or k == 'kernel_relative'}
                    tables['paired_updates'].append(dict(**key, step=step, role=role, **delta))


def main(root, out):
    require(not out.exists(), 'Use a new audit directory')
    m = records.read_json(root/'session.json')
    seal = records.digest(root/'integrity.json')
    require(seal == (root/'COMPLETE').read_text().strip(), 'Session seal')
    for name, sha in records.read_json(root/'integrity.json').items():
        require(records.digest(root/name) == sha, name)
    ref, _, refs = reference()
    require(m['state'] == 'complete' and m['stage'] == 'all' and m['selfcheck']['state'] == 'passed' and
            m['settings'] == settings() and m['seeds'] == list(SEEDS) and m['sample_steps'] == list(STEPS) and
            m['reference_sha256'] == refs and m['environment'] == ref['environment'] and
            m['probe_file_sha256'] == PROBE_FILE_SHA and m['data'] == ref['data'], 'Session protocol')
    for folder, hashes in [(HERE,m['source_sha256']), (E04,m['environment']['source_sha256']),
                           (LEGACY,m['environment']['legacy_source_sha256'])]:
        for name, sha in hashes.items():
            require(records.digest(folder/name) == sha, 'Source changed: '+name)
    require(list(m['entries']) == [f's{s}_{c}' for s in SEEDS for c in LABELS], '12 unique runs')
    tables = defaultdict(list)
    tables['trajectories'] = records.rows(root/'trajectories.csv')
    initial = records.read_json(root/'initial_states.json')
    require(all(initial['adam/'+h]['optimizer'] == ref['effective_optimizer'] for h in 'AB'), 'Adam convention')
    replay = trajectories.replay(tables['trajectories'], initial)
    require(m['replay'] == replay, 'Trajectory replay differs from run')
    training, valid, data = records.load_mnist()
    require(data == m['data'], 'Data identity')
    x, y, tr = training
    vx, vy, va = valid
    all_y = np.empty(60000, dtype=y.dtype)
    all_y[tr], all_y[va] = y, vy
    index = np.empty(60000, dtype=int)
    index[tr] = np.arange(len(tr))
    px = tr[np.random.default_rng(20261207).choice(len(tr), 256, replace=False)]
    require(records.ids_hash(px) == ref['probe_ids_bytes_sha256'], 'Probe ID order')
    counts, first_moment = Counter(), Counter()
    errors = dict(per_sample_ce_max_abs=0., mean_saved_ce_vs_logged_max_abs=0., probe_summary_max_abs=0.,
                  checkpoint_prediction_max_abs=0., w=0., m=0., v=0.)
    comparisons, init_hashes = {}, {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        orders = [records.ids_hash(tr[rng.permutation(len(tr))]) for _ in range(10)]
        require(orders == m['orders'][str(seed)], 'Seed order')
        if seed == 42:
            require(orders == ref['ordered_train_ids_sha256_by_epoch'], 'Historical training order')
        for label, case in CASES.items():
            name = f's{seed}_{label}'
            folder = root/'cases'/name
            entry = m['entries'][name]
            spec = records.read_json(folder/'config.json')
            require(records.json_hash(spec) == entry['protocol_sha256'] and spec == dict(case=case,
                    settings=dict(settings(), seed=seed), sample_steps=list(STEPS), data=data, orders=orders,
                    probe_file_sha256=PROBE_FILE_SHA, source_sha256=m['source_sha256']), 'Training config')
            require(records.digest(folder/'integrity.json') == entry['integrity_sha256'], 'Case seal')
            result = records.checked(folder, entry['protocol_sha256'])
            model = records.read_json(folder/'model.json')
            require(model['optimizer'] == ref['effective_optimizer'], 'Effective optimizer')
            layers = model['keras_model']['layers']
            require([r['class_name'] for r in layers[:2]] == ['InputLayer', 'Flatten'], 'Input')
            for layer, width, act in zip(layers[2:], [*case['hidden'], 10],
                                         [case['activation']]*len(case['hidden'])+['softmax'], strict=True):
                c = layer['config']
                require(layer['class_name'] == 'Dense' and c['units'] == width and c['activation'] == act and
                        c['kernel_initializer']['class_name'] == 'GlorotUniform' and
                        c['bias_initializer']['class_name'] == 'Zeros', 'Layer settings')
            # Reuse E04's sealed-evidence checks without treating these as new E04 runs.
            summary, history, probes, states = verify_case(folder, dict(case,group='E05'), result, va, vy,
                                                           px, all_y, orders, counts, errors)
            verify_checkpoints(folder, result, states, vx, vy, errors)
            counts['checkpoint_states'] += 3
            paired_init = init_hashes.setdefault((seed,summary['depth']), summary['initial_sha256'])
            require(summary['initial_sha256'] == paired_init, 'Pair mismatch')
            if seed == 42:
                comparisons[label] = compare_e04(folder, label, summary, history, states, probes, tables)
            samples(folder, seed, label, states, tr, (x, index), all_y, model['optimizer']['config'], tables, errors, first_moment)
            summary.pop('budget_offset_pct')
            coord = dict(seed=seed, case=label)
            tables['summary'].append(dict(**coord, **summary, directory=name, **entry))
            tables['history'].extend(dict(**coord, **r) for r in history)
            fields = ('epoch','step','layer','probe_n','kernel_rms','bias_rms','gradient_rms')
            tables['probe_gradients'].extend(dict(**coord, **{k:r[k] for k in fields}) for r in probes)
            print('Verified:', name, flush=True)
    require(len(set(init_hashes.values())) == 6, 'Expected six distinct initializations')
    pair(tables)
    sizes = dict(trajectories=48, summary=12, history=120, e04_comparison=40, sampled_steps=204, updates=1224,
                 probe_gradients=660, paired_validation=120, paired_updates=612)
    require({k:len(v) for k,v in tables.items()} == sizes, 'Table sizes')
    require(counts['E05_updates'] == 50640 and counts['processed_training_samples'] == 6480000 and
            counts['per_sample_rows'] == 720000 and counts['probe_states'] == 132, 'Run totals')
    require(first_moment['coordinates'] == sum(r['parameters'] * len(STEPS) for r in tables['summary']), 'Adam coordinates')
    counts.update(trajectories=len(replay), prescribed_events=len(tables['trajectories']),
                  sampled_steps=len(tables['sampled_steps']), sampled_layer_rows=len(tables['updates']),
                  sampled_tensors=2*len(tables['updates']), zero_kernel_denominators=sum(r['kernel_relative'] is None for r in tables['updates']))
    (out/'tables').mkdir(parents=True)
    for name, rows in tables.items():
        save_csv(out/f'tables/{name}.csv', rows)

    def write(name, obj):
        (out/name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8', newline='\n')

    config = {k:m[k] for k in ('base_commit','environment','source_sha256','reference_sha256','seeds','settings',
                               'data','probe_file_sha256','orders','sample_steps')}
    config.update(cases=CASES, optimizer=ref['effective_optimizer'], trajectory_initial=initial,
                  settings_seed_override='settings.seed is replaced by each seed in seeds; split_seed and probe_seed stay fixed')
    write('configuration.json', config)
    report = dict(state='passed', session=root.name, session_seal_sha256=seal, started_utc=m['started_utc'],
                  finished_utc=m['finished_utc'], counts=counts, table_rows=sizes, failures=m['failures'], selfcheck=m['selfcheck'],
                  trajectory_tolerance=trajectories.TOL, trajectory_replay=replay, sampled_adam_out_of_tolerance=[],
                  adam_first_moment_float32=first_moment,
                  bounds='See measure.check_adam: 8 eps on scaled moments; 2 ULP + 2e-6 times unrounded update for weights; add 1e-37 to each bound',
                  errors=errors, e04=dict(summary_matches=4, environment_and_effective_optimizer_match=True,
                  history_matches=40, model_and_adam_state_matches=44, probe_gradient_rows=220,
                  max_abs_validation_delta={k:max(abs(r[k]) for r in tables['e04_comparison'])
                                            for k in ('val_loss_delta','val_accuracy_delta_pp')}, local_checks=comparisons),
                  audited_sha256={p.relative_to(out).as_posix():records.digest(p) for p in sorted(out.rglob('*')) if p.is_file()})
    write('verification.json', report)
    print('Passed:', dict(counts), errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    main(args.session.resolve(), args.out.resolve())
