"""Synthetic, independent NumPy backpropagation and a full miniature training/write/read cycle."""
import math

from protocol import ACTIVATIONS, HERE, param_count, records, settings
from engine import build, probe, train_case
from run_matrix import environment, orders
import keras
import numpy as np


def analytic(z, name):
    if name == 'linear':
        return z, np.ones_like(z)
    if name == 'sigmoid':
        h = 1/(1+np.exp(-z))
        return h, h*(1-h)
    if name == 'tanh':
        h = np.tanh(z)
        return h, 1-h*h
    if name == 'relu':
        return np.maximum(z, 0), (z > 0).astype(float)
    if name == 'leaky_relu':
        return np.where(z > 0, z, .01*z), np.where(z > 0, 1., .01)
    cdf = .5*(1+np.vectorize(math.erf)(z/np.sqrt(2)))
    return z*cdf, cdf+z*np.exp(-.5*z*z)/np.sqrt(2*np.pi)


def check_gradients(model, hidden, adam, x, y, name):
    rows, raw, state = probe(model, hidden, adam, x, y, name)
    last = x.astype(float).reshape(len(y), -1)
    inputs, derivative = [], []
    max_error = 0.
    def check(actual, expected):
        nonlocal max_error
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-6)
        max_error = max(max_error, float(np.max(np.abs(actual-expected))))
    for i, layer in enumerate(hidden, 1):
        inputs.append(last)
        w, b = layer.get_weights()
        z = last @ w + b
        last, d = analytic(z, name)
        derivative.append(d)
        check(raw[f'L{i}_z'], z)
        check(raw[f'L{i}_h'], last)
    w, b = model.layers[-1].get_weights()
    logits = last @ w + b
    ex = np.exp(logits-logits.max(1, keepdims=True))
    probs = ex/ex.sum(1, keepdims=True)
    check(raw['probabilities'], probs)
    check(raw['loss'], -np.log(probs[np.arange(len(y)),y]).mean())
    dh = ((probs-np.eye(10)[y])/len(y)) @ w.T
    for j in reversed(range(len(hidden))):
        dz = dh*derivative[j]
        dk, db = inputs[j].T @ dz, dz.sum(0)
        for field, arr in (('dh', dh), ('dz', dz), ('kernel_grad', dk), ('bias_grad', db)):
            check(raw[f'L{j+1}_{field}'], arr)
        for field, arr in (('dh_rms', dh), ('dz_rms', dz), ('gradient_rms', np.r_[dk.ravel(), db]),
                           ('kernel_rms', dk), ('bias_rms', db)):
            check(rows[j][field], np.linalg.norm(arr.ravel())/np.sqrt(arr.size))
        dh = dz @ hidden[j].kernel.numpy().T
    return max_error


def main():
    cfg = dict(settings(), epochs=1, batch_size=7, validation_batch_size=4, probe_size=6)
    env, _ = environment()
    root = records.new_dir(HERE/'runs', 'selfcheck_')
    rng = np.random.default_rng(863)
    def data(n, offset):
        return (rng.uniform(0, 1, (n,28,28)).astype('float32'), rng.integers(0,10,n,dtype='int32'),
                np.arange(offset,offset+n,dtype='<i4'))
    training, valid = data(17,100), data(9,200)
    pos = np.random.default_rng(cfg['probe_seed']).choice(17,6,replace=False)
    np.save(root/'expected.npy', training[2][pos])
    orders_ref = orders(training[2], cfg)
    errors, hashes = {}, []
    for act in ACTIVATIONS:
        case = dict(group='synthetic', label=act, hidden=[7,4], activation=act, parameters=param_count([7,4]))
        folder = root/act
        folder.mkdir()
        model, hidden, adam = build(case, cfg)
        errors[act] = check_gradients(model, hidden, adam, training[0][pos], training[1][pos], act)
        result = train_case(folder, case, cfg, training, valid, 'synthetic', None, orders_ref, records.digest(root/'expected.npy'))
        hashes.append(result['initial_weights_sha256'])
        assert result['optimizer_iterations'] == 3 and result['processed_samples'] == 17
        assert len(records.rows(folder/'diagnostics.csv')) == 4 and len(records.rows(folder/'history.csv')) == 1
        restored = keras.models.load_model(folder/'final.keras')
        assert int(restored.optimizer.iterations) == 3
        with np.load(folder/'validation_E01.npz') as samples:
            np.testing.assert_array_equal(samples['mnist_ids'], valid[2])
            np.testing.assert_array_equal(samples['labels'], valid[1])
            probs = np.concatenate([restored(valid[0][i:i+4], training=False).numpy() for i in range(0,9,4)])
            np.testing.assert_array_equal(samples['probabilities'], probs)
            np.testing.assert_array_equal(samples['predicted'], probs.argmax(1))
            np.testing.assert_allclose(samples['cross_entropy'].mean(dtype=float), result['final']['val_loss'], rtol=1e-6)
        records.seal(folder)
        records.checked(folder, 'synthetic')
    assert len(set(hashes)) == 1
    records.save_json(root/'selfcheck.json', dict(state='passed', environment_sha256=records.json_hash(env),
        synthetic_samples=dict(train=17, validation=9, probe=6), optimizer_steps_per_case=3, hidden=[7,4],
        numpy_max_absolute_error=errors, common_initial_sha256=hashes[0],
        checks=['six analytic forward/chain rule checks in float64 including all gradient shapes and coordinate RMS',
                'same-path probe probabilities and before/after model/Adam state',
                'six serialized/reloaded final models, optimizer steps, prediction and per-sample reconstruction',
                'two probe nodes and one validation node per case; independent local directories and integrity seals']))
    print(root/'selfcheck.json', flush=True)


if __name__ == '__main__':
    main()
