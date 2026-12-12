"""Reconstruct the archive from sealed local attempts, never train. Fails on a missing measurement."""
import argparse
import csv
import hashlib
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from protocol import BASE, HERE, LEGACY, PROBE_FILE_SHA, REVIEW, ROOT, identity, matrix, records, settings
import numpy as np

COMPONENTS = ('gradient_rms', 'kernel_rms', 'bias_rms', 'relu_zero_fraction')
GRADIENTS = ('dz_rms', 'dh_rms', 'kernel_rms', 'bias_rms', 'gradient_rms')
LEGACY_TRAIN = '354b6db8b67a66e6d9c135102eb851073d29171c'
LEGACY_ARCHIVE = '60645cfdcc76facc785548354b4a7dd9cb689994'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, rtol=2e-12, atol=1e-15):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def save_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def archive_weights_hash(archive):
    h = hashlib.sha256()
    for i in range(len(archive)):
        a = np.ascontiguousarray(archive[f'arr_{i}'])
        h.update(f'{a.shape}:{a.dtype.str}:'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def softmax_ce(logits, labels):
    shifted = logits.astype(float) - logits.max(1, keepdims=True).astype(float)
    ex = np.exp(shifted)
    denom = ex.sum(1)
    return ex/denom[:,None], np.log(denom)-shifted[np.arange(len(labels)), labels]


def check_predictions(path, row, ids, labels, errors):
    with np.load(path, allow_pickle=False) as v:
        np.testing.assert_array_equal(v['mnist_ids'], ids)
        np.testing.assert_array_equal(v['labels'], labels)
        p, ce = softmax_ce(v['logits'], labels)
        saved_p, saved_ce, pred = v['probabilities'], v['cross_entropy'], v['predicted']
        require(p.shape == saved_p.shape == (len(ids),10) and saved_ce.shape == labels.shape, str(path))
        close(saved_p, p, 1e-5, 3e-7)
        close(saved_p.astype(float).sum(1), 1., 0, 4e-7)
        close(saved_ce, ce, 2e-6, 5e-7)
        np.testing.assert_array_equal(pred, saved_p.argmax(1))
        acc = np.mean(pred == labels)
        close(acc, float(row['val_accuracy']), 0, 0)
        close(saved_ce.mean(dtype=float), float(row['val_loss']), 5e-7, 1e-8)
        errors['per_sample_ce_max_abs'] = max(errors['per_sample_ce_max_abs'], float(np.max(abs(ce-saved_ce))))
        errors['mean_saved_ce_vs_logged_max_abs'] = max(errors['mean_saved_ce_vs_logged_max_abs'],
            abs(float(saved_ce.mean(dtype=float))-float(row['val_loss'])))
        return len(pred)


def check_diagnostics(folder, case, probes, states, probe_labels, counts, errors, epoch_steps):
    group, hidden, act = case['group'], case['hidden'], case['activation']
    for epoch in range(11):
        state = states[epoch]
        expected_step = epoch_steps[epoch]
        require(int(state['epoch']) == epoch and int(state['step']) == expected_step and
                int(state['iterations_before']) == int(state['iterations_after']) == expected_step and
                state['weights_before'] == state['weights_after'] and state['adam_before'] == state['adam_after'] and
                state['output_equal'] == 'True', f'Probe mutation at {folder.name}, E{epoch}')
        with np.load(folder/f'probe_E{epoch:02}.npz', allow_pickle=False) as raw:
            require(raw['probabilities'].shape == (len(probe_labels),10), 'Invalid probe output')
            close(raw['probabilities'].astype(float).sum(1), 1., 0, 4e-7)
            for j, width in enumerate(hidden, 1):
                row = probes[epoch,j]
                require(int(row['probe_n']) == len(probe_labels) and int(row['width']) == width and
                        int(row['step']) == expected_step and int(row['processed_samples']) == epoch*54000, 'Probe coordinates')
                close(float(row['probe_loss']), float(raw['loss']), 0, 0)
                def tensor(key):
                    a = raw[f'L{j}_{key}'].astype(float)
                    require(np.isfinite(a).all(), f'Invalid raw {key}')
                    return a
                prev = 784 if j == 1 else hidden[j-2]
                k, b = tensor('kernel_grad'), tensor('bias_grad')
                require(k.shape == (prev,width) and b.shape == (width,), 'Gradient shape')
                require(int(row['kernel_coordinates']) == k.size and int(row['bias_coordinates']) == b.size and
                        int(row['coordinates']) == k.size+b.size, 'Gradient coordinates')
                norm = lambda a: np.sqrt(np.sum(a*a)/a.size)
                combined = math.sqrt((k.size*float(row['kernel_rms'])**2+b.size*float(row['bias_rms'])**2)/(k.size+b.size))
                close(combined, float(row['gradient_rms']), 2e-12, 0)
                expected = dict(kernel_rms=norm(k), bias_rms=norm(b), gradient_rms=math.sqrt(((k*k).sum()+(b*b).sum())/(k.size+b.size)))
                for name in ('z','h','dz','dh'):
                    a = tensor(name)
                    require(a.shape == (len(probe_labels),width), 'Activation/gradient shape')
                    expected[name+'_rms'] = norm(a)
                    if name in ('z','h'):
                        expected[name+'_mean'] = a.mean()
                        expected[name+'_std'] = np.sqrt(np.mean((a-a.mean())**2))
                    if name == 'h' and act == 'relu':
                        expected['relu_zero_fraction'] = np.count_nonzero(a == 0)/a.size
                if act != 'relu':
                    require(row['relu_zero_fraction'] == '', 'Non-ReLU zero fraction must be empty')
                for field, value in expected.items():
                    observed = float(row[field])
                    close(observed, value, 2e-12, 0)
                    errors['probe_summary_max_abs'] = max(errors['probe_summary_max_abs'], abs(observed-value))
                    if field in GRADIENTS:
                        counts['zero_gradient_values'] += int(observed == 0)
                        counts['positive_gradient_values_le_1e-12'] += int(0 < observed <= 1e-12)
                counts[group+'_diagnostic_rows'] += 1
        counts['probe_states'] += 1


def verify_checkpoints(folder, result, states, vx, val_y, errors):
    import keras
    from train import state_hash
    keras.backend.clear_session()
    model = keras.models.load_model(folder/'final.keras')
    for field, weights in [('final',None), ('best_val_loss','best_loss.weights.h5'), ('best_val_accuracy','best_accuracy.weights.h5')]:
        if weights:
            model.load_weights(folder/weights)
        epoch = result[field]['epoch']
        state = states[epoch]
        require(int(model.optimizer.iterations) == result[field]['step'] and
                state_hash(model.weights) == state['weights_after'] and state_hash(model.optimizer.variables) == state['adam_after'],
                f'{field} saved model/Adam state mismatch')
        with np.load(folder/f'validation_E{epoch:02}.npz',allow_pickle=False) as data:
            pred = np.concatenate([model(vx[i:i+512], training=False).numpy() for i in range(0,len(val_y),512)])
            np.testing.assert_array_equal(pred, data['probabilities'])
            errors['checkpoint_prediction_max_abs'] = max(errors['checkpoint_prediction_max_abs'], float(np.max(abs(pred-data['probabilities']))))


def historical_inputs():
    verification = records.read_json(REVIEW/'verification.json')
    names = ['tables/'+key+'.csv' for key in ('label_sources','history_unique','diagnostics_layers','validation_nodes_49')]
    for name in [*names, 'track_a_atlas.pdf', 'input_sha256.csv']:
        require(records.digest(REVIEW/name) == verification['artifact_sha256'][name], f'Historical input changed: {name}')
    manifest = {r['path']: r['sha256'] for r in records.rows(REVIEW/'input_sha256.csv')}
    return verification, manifest


def compare_archive(summary, histories, diagnostics, m, out, source_dirs, source_rows):
    previous, input_hashes = historical_inputs()
    require(previous['data'] == m['data'] and previous['probe_sha256'] == m['probe_file_sha256'], 'Old data identity')
    src = {r['label']: r for r in records.rows(REVIEW/'tables/label_sources.csv')}
    old_h = {(r['source_case'], int(float(r['epoch']))):r for r in records.rows(REVIEW/'tables/history_unique.csv')}
    old_d = {(r['source_case'], int(float(r['epoch'])), int(r['layer'])):r for r in records.rows(REVIEW/'tables/diagnostics_layers.csv')}
    refs = {'E03-04/baseline':'E03-03/baseline', **{f'E04-01/D{d}-relu':f'E03-02/D{d}' for d in (2,4,8)}}
    histories_diff, probes_diff, protocol_check, maps = [], [], [], []
    for new, old in refs.items():
        source = src[old]
        actual = source['source_case']
        if old.endswith('baseline'):
            require(actual == 'E02-01/B128', 'Historical baseline source')
        if old.endswith('D2'):
            require(actual == src['E03-01/W128']['source_case'] == 'E03-01/W128', 'Shared W128/D2')
        require(source['source_commit'] == LEGACY_TRAIN, 'Old source commit')
        old_folder = (ROOT/source['history_csv']).parent
        def old_file(name):
            p = old_folder/name
            if not p.exists():
                return None
            require(records.digest(p) == input_hashes[p.relative_to(ROOT).as_posix()], f'Historical file changed: {name}')
            return p
        keys = dict(case=new, historical_label=old, historical_source=actual)
        maps.append(dict(**keys, historical_protocol_sha256=source['protocol_sha256'],historical_directory=source['case_directory'],
            historical_training_commit=LEGACY_TRAIN, historical_archive_commit=LEGACY_ARCHIVE, current_directory=source_dirs[new].name,
            current_protocol_sha256=m['entries'][new]['protocol_sha256']))
        def pair(field, before, now):
            status = 'unavailable' if before is None else ('equal' if before == now else 'different')
            protocol_check.append(dict(**keys, field=field, old_value=before, new_value=now, comparison=status))
        for field in ('dataset_sha256','train_ids_sha256','validation_ids_sha256','split_seed','train_n','validation_n'):
            pair(field, previous['data'][field], m['data'][field])
        pair('probe_ids_file_sha256',previous['probe_sha256'], m['probe_file_sha256'])
        old_env_file = old_file('environment.json')
        if old_env_file:
            old_env = records.read_json(old_env_file)
            for field in ('python','os','machine','processor','cpu_count','numpy','keras','tensorflow','matplotlib','backend','float_policy','devices','flags'):
                pair(field, old_env[field], m['environment'][field])
        old_model_file = old_file('model.json')
        new_model = records.read_json(source_dirs[new]/'model.json')
        if old_model_file:
            old_model = records.read_json(old_model_file)
            for field in ('initial_weights_sha256','optimizer'):
                pair(field, old_model[field], new_model[field])
        if old_file('passes.csv'):
            old_orders = [r['ordered_train_ids_sha256'] for r in records.rows(old_folder/'passes.csv')]
            pair('ten_ordered_train_id_hashes',old_orders,m['orders'])
        pair('probe_epochs','E1-E10','E0-E10')
        pair('probe_fields','parameter gradients and ReLU zeros','z/h moments, dz/dh and parameter gradients, ReLU zeros')
        pair('validation_storage','batch aggregates','batch aggregates plus per-sample outputs and logits')
        old_config_file = old_file('config.json')
        if old_config_file:
            prev_p = records.read_json(old_config_file)['protocol']
            cfg = m['settings']
            for field, expected in [('seed',cfg['seed']),('hidden',source_rows[new]['hidden']),('optimizer','Adam'),
                    ('hidden_activation','relu'),('output_activation','softmax'),('probe_seed',cfg['probe_seed']),
                    ('probe_size',cfg['probe_size']),('validation_batch_size',cfg['validation_batch_size'])]:
                pair('protocol_'+field,prev_p[field],expected)
        for r in histories[new]:
            epoch = int(r['epoch'])
            ref = old_h[actual, epoch]
            item = dict(**keys, epoch=epoch)
            for field in ('step','processed_samples','interval_samples','interval_steps','batch_size','last_batch_samples','learning_rate'):
                close(float(ref[field]),float(r[field]),0,0)
            for field in ('val_loss','val_accuracy','loss','accuracy'):
                a,b = float(ref[field]),float(r[field])
                item.update({field+'_old':a, field+'_new':b, field+'_delta':b-a})
            item['val_accuracy_delta_pp'] = 100*item['val_accuracy_delta']
            histories_diff.append(item)
        for r in diagnostics[new]:
            epoch, layer = int(r['epoch']), int(r['layer'])
            if epoch == 0:
                continue
            ref = old_d[actual,epoch,layer]
            item = dict(**keys, epoch=epoch, layer=layer)
            for field in ('probe_n','width','coordinates','kernel_coordinates','bias_coordinates','step'):
                close(float(ref[field]),float(r[field]),0,0)
            for field in COMPONENTS:
                a,b = float(ref[field]),float(r[field])
                item.update({field+'_old':a,field+'_new':b,field+'_delta':b-a})
            probes_diff.append(item)
    require(len(histories_diff) == 40 and len(probes_diff) == 160, 'Cross-batch joins')
    for name, table in [('rerun_history',histories_diff),('rerun_diagnostics',probes_diff),('rerun_protocol',protocol_check),('rerun_sources',maps)]:
        save_csv(out/(name+'.csv'),table)
    rows = []
    finals_old = {r['label']:r for r in records.rows(REVIEW/'tables/validation_nodes_49.csv')}
    for d in (1,2,3,4,6,8):
        for kind, label in [('width128',f'E03-02/D{d}'),('total192',f'E03-03/D{d}')]:
            r = finals_old[label]
            rows.append(dict(constraint=kind, acquisition='2026-12-07', label=label, source_case=r['source_case'], depth=d,
                architecture=r['architecture'], parameters=r['parameters'], val_accuracy=r['val_accuracy'], val_loss=r['val_loss'],train_seconds=r['train_seconds']))
        names = [('near109386', f'E03-04/D{d}')]
        if d in (2,4,8):
            names.append(('width128', f'E04-01/D{d}-relu'))
        if d == 2:
            names.append(('baseline', 'E03-04/baseline'))
        for kind, label in names:
            r = summary[label]
            rows.append(dict(constraint=kind, acquisition='2026-12-12', label=label, source_case=label, depth=d, architecture=r['architecture'],
                parameters=r['parameters'], val_accuracy=r['final_val_accuracy'], val_loss=r['final_val_loss'], train_seconds=r['train_seconds']))
    save_csv(out/'constraints.csv', rows)
    return dict(history_pairs=len(histories_diff), layer_pairs=len(probes_diff),
                validation_max_abs_delta={k:max(abs(r[k+'_delta']) for r in histories_diff) for k in ('val_loss','val_accuracy')},
                diagnostic_max_abs_delta={k:max(abs(r[k+'_delta']) for r in probes_diff) for k in COMPONENTS},
                protocol_fields_different=sorted({r['field'] for r in protocol_check if r['comparison']=='different'}))


def verify_case(folder, case, result, ids, val_y, probe_ids, all_y, order_hashes, counts, errors):
    model_rec = records.read_json(folder/'model.json')
    h = records.rows(folder/'history.csv')
    diagnostics = records.rows(folder/'diagnostics.csv')
    states = records.rows(folder/'probe_states.csv')
    batches = records.rows(folder/'batches.csv')
    depth = len(case['hidden'])
    require(len(h) == 10 and len(diagnostics) == 11*depth and len(states) == 11, folder.name)
    with np.load(folder/'initial.npz', allow_pickle=False) as initial:
        initial_hash = archive_weights_hash(initial)
        require(len(initial) == 2*(depth+1), 'Initial weight list')
        count = sum(initial[k].size for k in initial.files)
        dims = [784, *case['hidden'], 10]
        require(count == sum(a*b+b for a,b in zip(dims,dims[1:])) == case['parameters'] == model_rec['parameters'], 'Parameter count')
        for i,(a,b) in enumerate(zip(dims, dims[1:])):
            require(initial[f'arr_{2*i}'].shape == (a,b) and initial[f'arr_{2*i+1}'].shape == (b,) and
                    np.all(initial[f'arr_{2*i+1}'] == 0), 'Kernel/bias shape or initialization')
    require(initial_hash == model_rec['initial_weights_sha256'] == result['initial_weights_sha256'] == states[0]['weights_before'] and
            model_rec['initial_adam_sha256'] == states[0]['adam_before'], 'Initial model/Adam hashes')
    require(states[-1]['weights_after'] == result['final_weights_sha256'] and states[-1]['adam_after'] == result['final_adam_sha256'], 'Last probe state')
    require(records.digest(folder/'probe_mnist_ids.npy') == PROBE_FILE_SHA, 'Probe file hash')
    np.testing.assert_array_equal(np.load(folder/'probe_mnist_ids.npy'),probe_ids)
    by_epoch = defaultdict(list)
    for row in batches:
        by_epoch[int(row['epoch'])].append(row)
    seen = step = 0
    epoch_steps = [0]
    for epoch,r in enumerate(h,1):
        batch = by_epoch[epoch]
        lengths = [int(b['samples']) for b in batch]
        observed = sum(lengths)
        require(lengths == [128]*421+[112] and observed == 54000 and
                [int(b['step']) for b in batch] == list(range(step+1,step+1+len(batch))), 'Batch sizes or iteration counter')
        seen += observed
        step += len(batch)
        epoch_steps.append(step)
        require((epoch,step,seen,len(batch),observed,lengths[-1],128,6000,count) == tuple(int(r[k]) for k in
                ('epoch','step','processed_samples','interval_steps','interval_samples','last_batch_samples','batch_size','validation_n','parameters')), 'History budget')
        require(float(r['learning_rate']) == float(np.float32(.001)) and r['ordered_train_ids_sha256'] == order_hashes[epoch-1], 'Order/LR')
        close(math.fsum(float(b['loss_sum']) for b in batch)/observed,float(r['loss']))
        close(sum(int(b['correct']) for b in batch)/observed,float(r['accuracy']),0,0)
        for field in ('train_seconds','validation_seconds','diagnostic_seconds'):
            require(float(r[field]) > (float(h[epoch-2][field]) if epoch>1 else 0.), 'Timing monotonicity')
        counts['per_sample_rows'] += check_predictions(folder/f'validation_E{epoch:02}.npz', r, ids, val_y, errors)
    require(step == result['optimizer_iterations'] and seen == result['processed_samples'] and len(batches) == step, 'Final budget')
    dmap = {(int(r['epoch']),int(r['layer'])):r for r in diagnostics}
    check_diagnostics(folder,case,dmap,states,all_y[probe_ids],counts,errors,epoch_steps)
    best_loss = min(h,key=lambda r:float(r['val_loss']))
    best_acc = max(h,key=lambda r:float(r['val_accuracy']))
    for selected, field in ((h[-1],'final'),(best_loss,'best_val_loss'),(best_acc,'best_val_accuracy')):
        require(int(selected['epoch']) == result[field]['epoch'], 'First best/final epoch')
        for metric in ('val_accuracy','val_loss','step','processed_samples'):
            close(float(selected[metric]),result[field][metric],0,0)
    counts[case['group']+'_runs'] += 1
    counts[case['group']+'_validation_nodes'] += len(h)
    counts[case['group']+'_updates'] += step
    counts['processed_training_samples'] += seen
    summary = dict(architecture='x'.join(map(str,case['hidden'])), depth=depth, activation=case['activation'], parameters=count,
        budget_offset_pct=100*(count-BASE)/BASE if case['group']=='E03-04' else None, initial_sha256=initial_hash,
        final_epoch=h[-1]['epoch'], final_step=step, processed_samples=seen, final_val_loss=h[-1]['val_loss'],
        final_val_accuracy=h[-1]['val_accuracy'], best_loss_epoch=best_loss['epoch'], best_val_loss=best_loss['val_loss'],
        best_accuracy_epoch=best_acc['epoch'],best_val_accuracy=best_acc['val_accuracy'],
        **{k:h[-1][k] for k in ('train_seconds','validation_seconds','diagnostic_seconds')})
    return summary, h, diagnostics, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('out',type=Path,help='New directory for verified tables and records')
    args = parser.parse_args()
    root, out = args.session.resolve(), args.out.resolve()
    require(not out.exists(), 'Choose a new audit destination')
    m = records.read_json(root/'session.json')
    cases = matrix()
    require(m['state']=='complete' and list(m['entries']) == [identity(c) for c in cases] and m['settings']==settings(), 'Incomplete matrix')
    require(records.digest(root/'integrity.json') == (root/'COMPLETE').read_text().strip(), 'Session integrity')
    for filename, hash_value in records.read_json(root/'integrity.json').items():
        require(records.digest(root/filename) == hash_value, f'Session file changed: {filename}')
    for filename, hash_value in m['environment']['source_sha256'].items():
        require(records.digest(HERE/filename)==hash_value, f'Training source changed: {filename}')
    for filename, hash_value in m['environment']['legacy_source_sha256'].items():
        require(records.digest(LEGACY/filename)==hash_value, f'Legacy source changed: {filename}')
    old, _ = historical_inputs()
    archive = Path(os.environ['KERAS_HOME'])/'datasets/mnist.npz'
    require(records.digest(archive)==m['data']['dataset_sha256']==old['data']['dataset_sha256'], 'MNIST file hash')
    perm = np.random.default_rng(42).permutation(60000).astype('<i4')
    tr, va = perm[:54000],perm[54000:]
    with np.load(archive,allow_pickle=False) as f:
        all_y = f['y_train']
        vx = f['x_train'][va].astype('float32')/255.
    require(records.ids_hash(tr)==m['data']['train_ids_sha256'] and records.ids_hash(va)==m['data']['validation_ids_sha256'], 'Split hashes')
    px = tr[np.random.default_rng(20261207).choice(len(tr),256,replace=False)]
    rng = np.random.default_rng(42)
    order_hashes = [records.ids_hash(tr[rng.permutation(len(tr))]) for _ in range(10)]
    require(order_hashes==m['orders'], 'Session shuffles')
    counts = Counter({'zero_gradient_values':0,'positive_gradient_values_le_1e-12':0})
    errors = dict(per_sample_ce_max_abs=0., mean_saved_ce_vs_logged_max_abs=0., probe_summary_max_abs=0., checkpoint_prediction_max_abs=0.)
    summaries, histories, layers, sources, configs = {}, {}, {}, {}, {}
    states_all, sources_all = [], []
    for case in cases:
        name = identity(case)
        e = m['entries'][name]
        folder = root/'cases'/e['directory']
        result = records.checked(folder,e['protocol_sha256'])
        require(records.digest(folder/'integrity.json')==e['integrity_sha256'] and records.read_json(folder/'config.json')['case']==case,'Case seal or config mismatch')
        summary,h,d,states = verify_case(folder,case,result,va,all_y[va],px,all_y,order_hashes,counts,errors)
        verify_checkpoints(folder,result,states,vx,all_y[va],errors)
        counts['checkpoint_states'] += 3
        summaries[name], histories[name], layers[name], sources[name], configs[name] = summary,h,d,folder,case
        if case['group']=='E04-01':
            with np.load(root/f"initial_D{summary['depth']}.npz",allow_pickle=False) as template, np.load(folder/'initial.npz', allow_pickle=False) as actual:
                for k in template.files:
                    np.testing.assert_array_equal(template[k],actual[k])
                require(archive_weights_hash(template)==summary['initial_sha256'], 'Depth template hash')
        for native in states:
            states_all.append(dict(case=name,**native))
        sources_all.append(dict(case=name,run_directory=(folder.relative_to(HERE)).as_posix(), protocol_sha256=e['protocol_sha256'],
            integrity_sha256=e['integrity_sha256'], history_sha256=records.digest(folder/'history.csv'), diagnostics_sha256=records.digest(folder/'diagnostics.csv'),
            final_model_sha256=records.digest(folder/'final.keras'), best_loss_weights_sha256=records.digest(folder/'best_loss.weights.h5'),
            best_accuracy_weights_sha256=records.digest(folder/'best_accuracy.weights.h5')))
    expected = {'E03-04_runs':7,'E04-01_runs':18,'E03-04_validation_nodes':70,'E04-01_validation_nodes':180,
        'E03-04_updates':29540,'E04-01_updates':75960,'E03-04_diagnostic_rows':286,'E04-01_diagnostic_rows':924,
        'processed_training_samples':13500000,'per_sample_rows':1500000,'probe_states':275,'checkpoint_states':75}
    for k,v in expected.items():
        require(counts[k]==v,f'Observed {k} = {counts[k]}')
    out.mkdir(parents=True)
    tables = out/'tables'
    tables.mkdir()
    save_csv(tables/'summary.csv',[dict(case=k,**r) for k,r in summaries.items()])
    for filename,data in (('history',histories),('diagnostics_layers',layers)):
        save_csv(tables/(filename+'.csv'),[dict(case=k,**r) for k,series in data.items() for r in series])
    save_csv(tables/'probe_states.csv',states_all)
    save_csv(tables/'run_sources.csv',sources_all)
    reruns = compare_archive(summaries,histories,layers,m,tables,sources,configs)
    relative = []
    for case in cases:
        if case['group']!='E04-01':
            continue
        name = identity(case)
        control = f"E04-01/D{len(case['hidden'])}-relu"
        for r,ref in zip(histories[name],histories[control],strict=True):
            relative.append(dict(case=name,control=control,epoch=r['epoch'],val_loss_delta=float(r['val_loss'])-float(ref['val_loss']),
                val_accuracy_delta_pp=100*(float(r['val_accuracy'])-float(ref['val_accuracy']))))
    save_csv(tables/'activation_vs_relu.csv',relative)
    config = dict(settings=m['settings'],cases=cases,data=m['data'],environment=m['environment'],base_commit=m['base_commit'],
                  effective_optimizer=records.read_json(sources[identity(cases[0])]/'model.json')['optimizer'],
                  ordered_train_ids_sha256_by_epoch=order_hashes,probe_ids_file_sha256=PROBE_FILE_SHA,probe_ids_bytes_sha256=records.ids_hash(px))
    # Archive LF JSON so Git checkouts can reproduce the byte-level table/config hashes.
    def json_out(filename,data):
        import json
        (out/filename).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    json_out('configuration.json',config)
    json_out('verification.json',dict(state='passed',started_utc=m['started_utc'],finished_utc=m['finished_utc'],session=root.name,
        session_seal_sha256=records.digest(root/'integrity.json'),counts=dict(counts), reconstruction=errors, cross_batch=reruns,
        failures=m['failures'],selfcheck=m['selfcheck'], init_sha256_by_depth={str(d):summaries[f'E04-01/D{d}-relu']['initial_sha256'] for d in (2,4,8)},
        archive_inputs_sha256={k:old['artifact_sha256'][k] for k in ('tables/label_sources.csv','tables/history_unique.csv','tables/diagnostics_layers.csv',
                                                                   'tables/validation_nodes_49.csv','input_sha256.csv','track_a_atlas.pdf')},
        audited_files_sha256={p.relative_to(out).as_posix():records.digest(p) for p in [out/'configuration.json',*sorted(tables.glob('*.csv'))]}))
    print('Verified',dict(counts),flush=True)


if __name__ == '__main__':
    main()
