"""E05 measurement: synchronous snapshots outside a single traced training step."""
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
E04 = HERE.parent / 'structure-activation'
sys.path.insert(0, str(E04))
from protocol import PROBE_FILE_SHA, matrix, records, settings
from engine import build, probe, validation
from train import batch_metrics, state_hash
from audit import require
from trajectories import adam_step
import keras
import numpy as np
import tensorflow as tf

SEEDS = (42, 43, 44)
LABELS = ('D2-relu', 'D2-sigmoid', 'D8-relu', 'D8-sigmoid')
CASES = {name: next(c for c in matrix() if c['group'] == 'E04-01' and c['label'] == name) for name in LABELS}
STEPS = (*range(1, 9), *(422*i + 1 for i in range(1, 10)))


def variables(depth):
    return [layer + '_' + kind for layer in [*(f'L{i+1}' for i in range(depth)), 'out']
            for kind in ('kernel', 'bias')]


def make_step(model, adam, capture):
    params = model.trainable_variables

    @tf.function(input_signature=[tf.TensorSpec((None, 28, 28), tf.float32), tf.TensorSpec((None,), tf.int32)])
    def update(images, labels):
        with tf.GradientTape() as tape:
            probs = model(images, training=True)
            loss_sum, hits = batch_metrics(labels, probs)
            loss = loss_sum / tf.cast(tf.size(labels), loss_sum.dtype)
        gradients = tape.gradient(loss, params)
        adam.apply_gradients(zip(gradients, params))
        # The returned tensors are the arguments to this exact call, not a second backward pass.
        return loss_sum, hits, tf.identity(adam.iterations), gradients if capture else ()
    return update


def snapshot(model, adam, names, side):
    # .numpy() materializes independent host copies. Never schedule before/after reads in the graph.
    values = {f't_{side}': adam.iterations.numpy()}
    for name, param, m, v in zip(names, model.trainable_variables, adam._momentums, adam._velocities, strict=True):
        for key, var in [('w', param), ('m', m), ('v', v)]:
            values[f'{name}_{key}{side}'] = var.numpy()
    return values


def check_adam(data, name, config):
    """Replay one sampled tensor; bound cancellation in m and final float32 rounding in W."""
    w, m, v, g, w1, m1, v1 = (data[f'{name}_{k}'] for k in ('w0','m0','v0','g','w1','m1','v1'))
    require(all(a.dtype == np.float32 and a.shape == w.shape and np.isfinite(a).all()
                for a in (w,m,v,g,w1,m1,v1)), name)
    p, pm, pv, change = adam_step(w, g, m, v, int(data['t_1']), config)
    eps = np.finfo(np.float32).eps
    limits = {'m': 8*eps*(abs(m) + .1*abs(g)), 'v': 8*eps*(abs(v) + .001*g*g),
              'w': 2*abs(np.spacing(p)) + 2e-6*abs(change)}
    errors = {}
    for k, actual, ref in [('m', m1, pm), ('v', v1, pv), ('w', w1, p)]:
        err = abs(actual.astype(float)-ref)
        if not np.all(err <= limits[k] + 1e-37):
            raise ValueError(f'{name} step {data["t_1"]}: {k} exceeds float32 bound; max error {err.max()}')
        errors[k] = float(err.max())
    return errors


def run_case(folder, case, cfg, training, valid, key, expected_orders, probe_hash, sample_steps, expected_init=None):
    x, y, ids = training
    model, hidden, adam = build(case, cfg)
    names = variables(len(hidden))
    require(all(p is q for p, q in zip(model.trainable_variables,
            [v for layer in [*hidden, model.layers[-1]] for v in (layer.kernel, layer.bias)], strict=True)), 'Variable order')
    initial = state_hash(model.weights)
    require(expected_init is None or initial == expected_init, 'Initial weights differ')
    require(int(adam.iterations) == 0 and not any(np.any(v.numpy()) for v in adam.variables[2:]), 'Fresh Adam')
    optimizer = keras.optimizers.serialize(adam)
    require(optimizer == records.read_json(E04/'results/configuration.json')['effective_optimizer'], 'Adam config differs')
    np.savez(folder/'initial.npz', *model.get_weights())
    records.save_json(folder/'model.json', dict(initial_weights_sha256=initial, initial_adam_sha256=state_hash(adam.variables),
                      keras_model=model.get_config(), optimizer=optimizer, parameters=model.count_params()))
    positions = np.random.default_rng(cfg['probe_seed']).choice(len(y), cfg['probe_size'], replace=False)
    np.save(folder/'probe_mnist_ids.npy', ids[positions].astype('<i4'))
    require(records.digest(folder/'probe_mnist_ids.npy') == probe_hash, 'Probe IDs')
    rng = np.random.default_rng(cfg['seed'])
    plain, sampled = (make_step(model, adam, flag) for flag in (False, True))
    history = []
    steps = seen = 0
    times = dict(train_seconds=0., validation_seconds=0., diagnostic_seconds=0.)
    with ExitStack() as stack:
        batch_log, epoch_log, probe_log, state_log = [stack.enter_context(records.table(folder/(s+'.csv')))
            for s in ('batches', 'history', 'diagnostics', 'probe_states')]

        def observe(epoch):
            tic = perf_counter()
            rows, raw, state = probe(model, hidden, adam, x[positions], y[positions], case['activation'])
            times['diagnostic_seconds'] += perf_counter()-tic
            coords = dict(epoch=epoch, step=steps, processed_samples=seen)
            state_log(dict(**coords, **state))
            for r in rows:
                probe_log(dict(**coords, **r))
            np.savez_compressed(folder/f'probe_E{epoch:02}.npz', **raw)

        observe(0)
        for epoch in range(1, cfg['epochs']+1):
            adam.learning_rate.assign(cfg['learning_rate'])
            rate = float(adam.learning_rate.numpy())
            order = rng.permutation(len(y))
            ordered_ids = ids[order]
            order_hash = records.ids_hash(ordered_ids)
            require(order_hash == expected_orders[epoch-1], 'Training order')
            np.save(folder/f'order_E{epoch:02}.npy', ordered_ids)
            start_step, used, total, hits = steps, 0, 0., 0
            for start in range(0, len(y), cfg['batch_size']):
                tic = perf_counter()
                idx = order[start:start+cfg['batch_size']]
                record = steps+1 in sample_steps
                if record:
                    raw = snapshot(model, adam, names, 0)
                    require(raw['t_0'] == steps and len(idx) == cfg['batch_size'], 'Before snapshot')
                update = sampled if record else plain
                value, correct, iteration, grads = update(x[idx], y[idx].astype(np.int32, copy=False))
                loss_sum, correct, actual = float(value.numpy()), int(correct.numpy()), int(iteration.numpy())
                require(actual == steps+1 and np.isfinite(loss_sum), 'Expected exactly one update')
                if record:
                    raw.update(snapshot(model, adam, names, 1))
                    require(raw['t_1'] == actual, 'After snapshot')
                    raw.update({f'{k}_g': g.numpy() for k, g in zip(names, grads, strict=True)})
                    np.savez(folder/f'update_{actual:04}.npz', **raw, ids=ids[idx], learning_rate=rate,
                             loss_sum=loss_sum, correct=correct, epoch=epoch)
                times['train_seconds'] += perf_counter()-tic
                steps, seen, used = actual, seen+len(idx), used+len(idx)
                total += loss_sum
                hits += correct
                batch_log(dict(epoch=epoch, step=steps, samples=len(idx), loss_sum=loss_sum, correct=correct,
                               ids_sha256=records.ids_hash(ids[idx])))
            tic = perf_counter()
            vl, va, predictions = validation(model, valid, cfg['validation_batch_size'])
            times['validation_seconds'] += perf_counter()-tic
            np.savez_compressed(folder/f'validation_E{epoch:02}.npz', **predictions)
            observe(epoch)
            row = dict(epoch=epoch, step=steps, processed_samples=seen, interval_steps=steps-start_step,
                       interval_samples=used, last_batch_samples=len(idx), batch_size=cfg['batch_size'], learning_rate=rate,
                       validation_n=len(valid[1]), parameters=model.count_params(), ordered_train_ids_sha256=order_hash,
                       loss=total/used, accuracy=hits/used, val_loss=vl, val_accuracy=va, **times)
            if not history or vl < min(r['val_loss'] for r in history):
                model.save_weights(folder/'best_loss.weights.h5')
            if not history or va > max(r['val_accuracy'] for r in history):
                model.save_weights(folder/'best_accuracy.weights.h5')
            epoch_log(row)
            history.append(row)
            print(f'{folder.name}  E{epoch:02}  step={steps}  samples={seen}', flush=True)
    model.save(folder/'final.keras')
    result = dict(state='complete', protocol_sha256=key, initial_weights_sha256=initial,
                  final_weights_sha256=state_hash(model.weights), final_adam_sha256=state_hash(adam.variables),
                  parameters=model.count_params(), optimizer_iterations=int(adam.iterations), processed_samples=seen,
                  final=history[-1], best_val_loss=min(history, key=lambda r: r['val_loss']),
                  best_val_accuracy=max(history, key=lambda r: r['val_accuracy']))
    records.save_json(folder/'result.json', result)
    return result
