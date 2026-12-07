"""Regression checks on synthetic samples. No MNIST training and no Track B."""
from dataclasses import replace

from config import Case, protocol, select
from records import RUNS, ids_hash, json_hash, new_dir, read_json, rows, save_json
from run import run_selection
from train import make_model, observe, state_hash, validate
import keras
import tensorflow as tf
import numpy as np


def check_matrix():
    catalog = select(['all'])
    profiles = {c.name: protocol(c, 54_000) for c in catalog}
    assert len(profiles) == 49 and len({json_hash(p) for p in profiles.values()}) == 37
    sizes = (16, 32, 64, 128, 256, 512, 1024)
    expected = (67520, 135008, 270000, 540000, 1080000, 2150032, 4299792)
    for b, total in zip(sizes, expected):
        p = profiles[f'E02-02/B{b}']
        assert sum(t['updates'] for t in p['passes']) == 4220
        assert sum(t['samples'] for t in p['passes']) == total
        assert p['validation_steps'] == list(range(422, 4221, 422))
        assert profiles[f'E02-01/B{b}'] == profiles[f'E02-03A/fixed-B{b}']
    for label in ('E02-02/B128', 'E02-03A/scaled-B128', 'E02-03B/S01', 'E03-03/baseline'):
        assert profiles[label] == profiles['E02-01/B128']
    assert profiles['E03-01/W128'] == profiles['E03-02/D2']
    s03 = profiles['E02-03B/S03']['passes']
    assert [r['batch_size'] for r in s03] == [128]*3 + [256]*3 + [512]*4
    assert sum(r['updates'] for r in s03) == 2323
    assert [r['learning_rate'] for r in profiles['E02-03B/S02']['passes']] == [.001]*3 + [.0005]*3 + [.00025]*4
    assert all(sum(profiles[f'E03-03/D{d}']['hidden']) == 192 for d in (1,2,3,4,6,8))
    return len(profiles), 37


def synthetic():
    rng = np.random.default_rng(17)
    def data(n, offset):
        return (rng.random((n, 28, 28), dtype=np.float32), rng.integers(0, 10, n, dtype=np.int32),
                np.arange(offset, offset+n, dtype=np.int32))
    tr, va = data(13, 0), data(5, 13)
    return tr, va, dict(dataset='Synthetic check', train_ids_sha256=ids_hash(tr[2]),
                        validation_ids_sha256=ids_hash(va[2]), train_n=13, validation_n=5, generator_seed=17)


def check_probe_and_metrics(data):
    # Compare the actual TensorFlow layer probe with an independent NumPy forward/backward pass.
    tr, va, _ = data
    p = protocol(Case('E03-02/D2', hidden=(7, 5)), len(tr[1]))
    model, layers, adam = make_model(p)
    network = keras.Model(model.inputs[0], [layer.output for layer in layers] + [model.outputs[0]])
    wx = tr[0].astype(np.float64).reshape(len(tr[1]), -1)
    wy = tr[1]
    values = [wx]
    for layer in layers:
        k,b = layer.get_weights()
        values.append(np.maximum(values[-1] @ k + b, 0.))
    out_k,out_b = model.layers[-1].get_weights()
    logits = values[-1] @ out_k + out_b
    prob = np.exp(logits - logits.max(axis=1,keepdims=True))
    prob /= prob.sum(axis=1,keepdims=True)
    prob[np.arange(len(wy)),wy] -= 1.
    delta = (prob @ out_k.T) / len(wy)
    before = state_hash([*model.weights, *adam.variables])
    measured = observe(network, layers, model, adam, tr[0], wy)
    for i in reversed(range(len(layers))):
        delta *= values[i+1] > 0
        gradients = np.r_[(values[i].T @ delta).ravel(), delta.sum(axis=0)]
        np.testing.assert_allclose(measured[i]['gradient_rms'], np.sqrt(np.mean(gradients**2)), rtol=2e-5)
        assert measured[i]['relu_zero_fraction'] == np.mean(values[i+1] == 0)
        delta = delta @ layers[i].get_weights()[0].T
    val_loss, val_acc = validate(model, va[0], va[1], 2)
    ref = model(va[0], training=False).numpy()
    np.testing.assert_allclose(val_loss, -np.log(ref[np.arange(len(ref)), va[1]]).mean(), rtol=2e-6)
    assert val_acc == (ref.argmax(axis=1) == va[1]).mean()
    assert before == state_hash([*model.weights, *adam.variables])


def check_run(root, data):
    fixed = Case('E02-02/B4', hidden=(7,5), batches=((1,4),), target=6, stride=2)
    changing = Case('E02-03B/S03', hidden=(7,5), epochs=3, batches=((1,4),(2,7),(3,10)),
                    rates=((1,.001),(2,.0005),(3,.00025)))
    probed = replace(changing, name='E03-02/D2')
    first = run_selection([fixed, changing, probed], data, root)
    manifest = read_json(first/'selection.json')
    folders = [root/'cases'/e['case_directory'] for e in manifest['entries']]
    hist = rows(folders[0]/'history.csv')
    assert [int(h['step']) for h in hist] == [2,4,6]
    assert [int(h['processed_samples']) for h in hist] == [8,13,21]
    assert [int(h['interval_samples']) for h in hist] == [8,5,8]
    assert [int(h['last_batch_samples']) for h in hist] == [4,1,4]
    # Replay with eager Keras mean loss and per-example arithmetic across a unit tail.
    reference, _, opt = make_model(protocol(fixed, len(data[0][1])))
    tr_x, tr_y, _ = data[0]
    rng = np.random.default_rng(fixed.seed)
    errors, hits, node = [], [], 0
    order = np.empty(0, dtype=int)
    for step in range(1, 7):
        if len(order) == 0:
            order = rng.permutation(len(tr_y))
        batch_ids, order = order[:4], order[4:]
        labels = tr_y[batch_ids]
        with tf.GradientTape() as tape:
            pred = reference(tr_x[batch_ids], training=True)
            mean_loss = keras.losses.SparseCategoricalCrossentropy()(labels, pred)
        opt.apply_gradients(zip(tape.gradient(mean_loss, reference.trainable_variables), reference.trainable_variables))
        estimates = pred.numpy()
        errors.extend(-np.log(estimates[np.arange(len(labels)), labels]))
        hits.extend(estimates.argmax(axis=1) == labels)
        if step % 2 == 0:
            np.testing.assert_allclose(float(hist[node]['loss']), np.mean(errors), rtol=3e-5)
            assert float(hist[node]['accuracy']) == np.mean(hits)
            errors, hits, node = [], [], node+1
    end = read_json(folders[0]/'result.json')
    assert (end['completed_passes'], end['samples_in_partial_pass'], end['optimizer_iterations']) == (1,8,6)
    for folder in folders:
        history = rows(folder/'history.csv')
        result = read_json(folder/'result.json')
        for h in history:
            assert float(h['samples_per_second']) == int(h['processed_samples'])/float(h['train_seconds'])
            assert float(h['updates_per_second']) == int(h['step'])/float(h['train_seconds'])
        assert result['best_val_loss']['step'] == int(min(history, key=lambda h: float(h['val_loss']))['step'])
        assert result['best_val_accuracy']['step'] == int(max(history, key=lambda h: float(h['val_accuracy']))['step'])
    switches = rows(folders[1]/'passes.csv')
    assert [int(r['last_step']) for r in switches] == [4,6,8]
    assert [int(r['last_batch_samples']) for r in switches] == [1,6,3]
    np.testing.assert_allclose([float(r['learning_rate']) for r in switches], [.001,.0005,.00025], rtol=1e-7)
    boundaries = rows(folders[1]/'boundaries.csv')
    for end_i in (1,3):
        for k in ('weights_sha256','adam_sha256','optimizer_iterations'):
            assert boundaries[end_i][k] == boundaries[end_i+1][k]
    diag = rows(folders[2]/'diagnostics.csv')
    assert len(diag) == 6 and [int(d['layer']) for d in diag] == [1,2]*3
    assert len(np.unique(np.load(folders[2]/'probe_mnist_ids.npy'))) == 13
    final = read_json(folders[2]/'result.json')
    assert final['trainable_parameters'] == (784+1)*7 + (7+1)*5 + (5+1)*10
    for k in ('weights_sha256', 'adam_sha256', 'optimizer_iterations'):
        assert final[k] == read_json(folders[1]/'result.json')[k]
    restored = keras.models.load_model(folders[2]/'final.keras')
    assert state_hash(restored.weights) == final['weights_sha256']
    assert state_hash(restored.optimizer.variables) == final['adam_sha256']
    assert int(restored.optimizer.iterations.numpy()) == 8
    # A subsequent invocation requests an equivalent label and must point to the original case.
    second = run_selection([replace(fixed, name='E02-03A/fixed-B4'),
                            replace(fixed, name='E02-03A/scaled-B4')], data, root)
    e = read_json(second/'selection.json')['entries'][0]
    assert e['action'] == 'reused' and e['case_directory'] == folders[0].name and e['source_case'] == fixed.name
    assert read_json(second/'selection.json')['entries'][1]['action'] == 'reused'
    return first, second


def main():
    label_count, distinct = check_matrix()
    root = new_dir(RUNS/'selfchecks', 'synthetic_')
    print(f'Synthetic check: {root}', flush=True)
    data = synthetic()
    check_probe_and_metrics(data)
    first, second = check_run(root, data)
    save_json(root/'checks.json', dict(dataset='synthetic', matrix_labels=label_count, distinct_protocols=distinct,
              fixed_steps=[2,4,6], processed_samples=[8,13,21], schedule_steps=[4,6,8], diagnostics_rows=6,
              checked=['independent NumPy MLP gradients and validation metrics', 'model and Adam continuity',
                       'diagnosed vs unprobed final state', 'partial pass and tail-weighted metrics vs eager replay', 'best and final rows',
                       'two throughput definitions', 'reloaded final Adam and model', 'cross-session reuse'], sessions=[first.name, second.name]))
    print(f'PASS: {root}', flush=True)


if __name__ == '__main__':
    main()
