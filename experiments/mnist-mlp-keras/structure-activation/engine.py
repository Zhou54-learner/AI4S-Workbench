"""Serial single-case training. Probe tensors and validation predictions stay in the run directory."""
import hashlib
from contextlib import ExitStack
from time import perf_counter

from protocol import BASE, param_count, records
from train import batch_metrics, make_model, state_hash
import keras
import numpy as np
import tensorflow as tf


def build(case, cfg):
    activation = case['activation']
    if activation == 'leaky_relu':
        activation = keras.layers.LeakyReLU(negative_slope=cfg['leaky_relu_negative_slope'])
    # Keras' serializable 'gelu' is the exact form. The independent synthetic check tests this.
    model, hidden, adam = make_model(dict(seed=cfg['seed'], hidden=case['hidden'], hidden_activation=activation,
        output_activation='softmax', optimizer='Adam', passes=[dict(learning_rate=cfg['learning_rate'])]))
    count = sum(int(np.prod(v.shape)) for v in model.trainable_variables)
    if count != param_count(case['hidden']) or count != case['parameters']:
        raise ValueError(f'Parameter count {count} for {case}')
    if case['group'] == 'E03-04' and abs(count / BASE - 1) >= .005:
        raise ValueError('Outside parameter budget')
    return model, hidden, adam


def values(variable):
    return np.asarray(variable, dtype=np.float64)


def rms(a):
    return float(np.sqrt(np.mean(np.square(values(a)))))


def probe(model, hidden, adam, x, y, activation):
    before = (state_hash(model.weights), state_hash(adam.variables), int(adam.iterations.numpy()))
    # Expose the two tensors on each actual Dense computation. Every derivative below is
    # taken on this single loss path, with the very same variables and activation callables.
    z_list, h_list = [], []
    with tf.GradientTape() as tape:
        h = model.layers[0](x, training=False)  # Flatten
        for layer in hidden:
            z = keras.ops.add(keras.ops.matmul(h, layer.kernel), layer.bias)
            h = layer.activation(z)
            z_list.append(z)
            h_list.append(h)
        probabilities = model.layers[-1](h, training=False)
        loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, probabilities))
    variables = [v for layer in hidden for v in (layer.kernel, layer.bias)]
    gradients = tape.gradient(loss, [*z_list, *h_list, *variables])
    if any(g is None for g in gradients):
        raise RuntimeError('Disconnected probe gradient')
    np.testing.assert_array_equal(probabilities.numpy(), model(x, training=False).numpy())
    depth = len(hidden)
    rows, raw = [], dict(probabilities=probabilities.numpy(), loss=np.asarray(loss))
    for i, layer in enumerate(hidden):
        z, h = z_list[i].numpy(), h_list[i].numpy()
        dz, dh = gradients[i].numpy(), gradients[depth+i].numpy()
        k, b = (v.numpy() for v in gradients[2*depth+2*i:2*depth+2*i+2])
        for a in (z, h, dz, dh):
            if a.shape != (len(y), layer.units):
                raise RuntimeError('Probe tensor shape mismatch')
        if k.shape != tuple(layer.kernel.shape) or b.shape != tuple(layer.bias.shape):
            raise RuntimeError('Parameter gradient shape mismatch')
        tensors = dict(z=z, h=h, dz=dz, dh=dh, kernel_grad=k, bias_grad=b)
        if not all(np.isfinite(a).all() for a in tensors.values()) or not np.isfinite(float(loss)):
            raise FloatingPointError('Non-finite probe tensor or loss')
        raw.update({f'L{i+1}_{key}': a for key, a in tensors.items()})
        row = dict(layer=i+1, width=layer.units, coordinates=k.size+b.size, kernel_coordinates=k.size,
                   bias_coordinates=b.size, probe_n=len(y), probe_loss=float(loss), kernel_rms=rms(k), bias_rms=rms(b),
                   gradient_rms=rms(np.concatenate([k.ravel(), b])), dz_rms=rms(dz), dh_rms=rms(dh),
                   relu_zero_fraction=float(np.mean(h == 0)) if activation == 'relu' else None)
        for name, a in (('z', values(z)), ('h', values(h))):
            row.update({name+'_mean': float(a.mean()), name+'_std': float(a.std()), name+'_rms': rms(a)})
        rows.append(row)
    after = (state_hash(model.weights), state_hash(adam.variables), int(adam.iterations.numpy()))
    if before != after:
        raise RuntimeError('Probe changed model weights, optimizer variables or iteration')
    state = dict(weights_before=before[0], weights_after=after[0], adam_before=before[1], adam_after=after[1],
                 iterations_before=before[2], iterations_after=after[2], output_equal=True)
    return rows, raw, state


def validation(model, data, size):
    x, y, ids = data
    logits, probabilities, losses = [], [], []
    total_loss, hits = 0., 0
    for start in range(0, len(y), size):
        labels = y[start:start+size]
        probs = model(x[start:start+size], training=False)
        ce = keras.losses.sparse_categorical_crossentropy(labels, probs)
        total_loss += float(tf.reduce_sum(ce))
        pred = tf.argmax(probs, axis=1, output_type=tf.int32)
        hits += int(tf.reduce_sum(tf.cast(tf.equal(pred, tf.cast(labels, tf.int32)), tf.int32)))
        # The original Softmax caches logits for Keras' numerically stable cross entropy.
        logits.append(probs._keras_logits.numpy())
        probabilities.append(probs.numpy())
        losses.append(ce.numpy())
    probs = np.concatenate(probabilities)
    result = dict(mnist_ids=ids, labels=y, predicted=probs.argmax(1).astype(np.uint8),
                  probabilities=probs, logits=np.concatenate(logits), cross_entropy=np.concatenate(losses))
    if not np.isfinite(total_loss) or not all(np.isfinite(result[k]).all() for k in ('probabilities','logits','cross_entropy')):
        raise FloatingPointError('Non-finite validation output')
    return total_loss/len(y), hits/len(y), result


def train_case(folder, case, cfg, training, valid, key, initial, expected_orders, expected_probe):
    x, y, ids = training
    n = len(y)
    model, hidden, adam = build(case, cfg)
    if initial is not None:
        with np.load(initial, allow_pickle=False) as source:
            template = [source[f'arr_{i}'] for i in range(len(model.weights))]
        template_hash = hashlib.sha256()
        for a in template:
            template_hash.update(f'{a.shape}:{a.dtype.str}:'.encode())
            template_hash.update(np.ascontiguousarray(a).tobytes())
        model.set_weights(template)
        if state_hash(model.weights) != template_hash.hexdigest():
            raise ValueError('Ordered initialization hash differs from depth template')
        for actual, expected in zip(model.get_weights(), template, strict=True):
            np.testing.assert_array_equal(actual, expected)
    initial_hash = state_hash(model.weights)
    if any(np.any(v.numpy()) for v in adam.variables[2:]) or int(adam.iterations) != 0:
        raise ValueError('Adam is not fresh')
    np.savez_compressed(folder/'initial.npz', *model.get_weights())
    records.save_json(folder/'model.json', dict(initial_weights_sha256=initial_hash, initial_adam_sha256=state_hash(adam.variables),
        keras_model=model.get_config(), optimizer=keras.optimizers.serialize(adam), parameters=model.count_params()))
    order_rng = np.random.default_rng(cfg['seed'])
    pos = np.random.default_rng(cfg['probe_seed']).choice(n, cfg['probe_size'], replace=False)
    np.save(folder/'probe_mnist_ids.npy', ids[pos].astype('<i4'), allow_pickle=False)
    if records.digest(folder/'probe_mnist_ids.npy') != expected_probe:
        raise ValueError('Probe IDs differ from reference')
    px, py = x[pos], y[pos]

    @tf.function(input_signature=[tf.TensorSpec((None, 28, 28), tf.float32), tf.TensorSpec((None,), tf.int32)])
    def update(images, labels):
        with tf.GradientTape() as tape:
            probs = model(images, training=True)
            loss_sum, correct = batch_metrics(labels, probs)
            loss = loss_sum / tf.cast(tf.size(labels), loss_sum.dtype)
        adam.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss_sum, correct, tf.identity(adam.iterations)

    history = []
    step, seen = 0, 0
    totals = dict(train_seconds=0., validation_seconds=0., diagnostic_seconds=0.)
    with ExitStack() as stack:
        log_history, log_probe, log_state, log_batch = [stack.enter_context(records.table(folder/(name+'.csv')))
            for name in ('history', 'diagnostics', 'probe_states', 'batches')]

        def observe(epoch):
            tic = perf_counter()
            measurements, tensors, state = probe(model, hidden, adam, px, py, case['activation'])
            totals['diagnostic_seconds'] += perf_counter()-tic
            coords = dict(epoch=epoch, step=step, processed_samples=seen)
            log_state(dict(**coords, **state))
            for item in measurements:
                log_probe(dict(**coords, **item))
            np.savez_compressed(folder/f'probe_E{epoch:02}.npz', **tensors)

        observe(0)
        for epoch in range(1, cfg['epochs']+1):
            adam.learning_rate.assign(cfg['learning_rate'])
            rate = float(adam.learning_rate.numpy())
            tic = perf_counter()
            order = order_rng.permutation(n)
            totals['train_seconds'] += perf_counter()-tic
            order_hash = records.ids_hash(ids[order])
            if order_hash != expected_orders[epoch-1]:
                raise ValueError('Traversal differs from reference')
            first_step = step
            used, loss_total, hits_total = 0, 0., 0
            for start in range(0, n, cfg['batch_size']):
                tic = perf_counter()
                positions = order[start:start+cfg['batch_size']]
                count = len(positions)
                loss_sum, hits, actual = update(x[positions], y[positions].astype(np.int32, copy=False))
                loss_sum, hits, actual = float(loss_sum.numpy()), int(hits.numpy()), int(actual.numpy())
                totals['train_seconds'] += perf_counter()-tic
                if actual != step+1 or not np.isfinite(loss_sum):
                    raise RuntimeError(f'Unexpected update at step {actual}')
                step = actual
                seen += count
                used += count
                loss_total += loss_sum
                hits_total += hits
                log_batch(dict(epoch=epoch, step=step, samples=count, loss_sum=loss_sum, correct=hits))
            tic = perf_counter()
            val_loss, val_accuracy, sample_data = validation(model, valid, cfg['validation_batch_size'])
            totals['validation_seconds'] += perf_counter()-tic
            np.savez_compressed(folder/f'validation_E{epoch:02}.npz', **sample_data)
            observe(epoch)
            row = dict(epoch=epoch, step=step, processed_samples=seen, interval_steps=step-first_step, interval_samples=used,
                       last_batch_samples=count, batch_size=cfg['batch_size'], learning_rate=rate, validation_n=len(valid[1]),
                       parameters=model.count_params(), ordered_train_ids_sha256=order_hash, loss=loss_total/used, accuracy=hits_total/used,
                       val_loss=val_loss, val_accuracy=val_accuracy, **totals)
            if not history or val_loss < min(r['val_loss'] for r in history):
                model.save_weights(folder/'best_loss.weights.h5')
            if not history or val_accuracy > max(r['val_accuracy'] for r in history):
                model.save_weights(folder/'best_accuracy.weights.h5')
            history.append(row)
            log_history(row)
            print(f"{case['group']}/{case['label']} E{epoch:02}  step={step}  samples={seen}", flush=True)
    model.save(folder/'final.keras')
    result = dict(state='complete', protocol_sha256=key, initial_weights_sha256=initial_hash, final_weights_sha256=state_hash(model.weights),
                  final_adam_sha256=state_hash(adam.variables), parameters=model.count_params(), optimizer_iterations=int(adam.iterations),
                  processed_samples=seen, final=history[-1], best_val_loss=min(history, key=lambda r: r['val_loss']),
                  best_val_accuracy=max(history, key=lambda r: r['val_accuracy']))
    records.save_json(folder/'result.json', result)
    return result
