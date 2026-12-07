"""One fresh Track A model per effective protocol, one Adam across all its passes."""
import hashlib
from contextlib import ExitStack
from time import perf_counter

from records import ids_hash, save_json, table
import keras
import numpy as np
import tensorflow as tf


def state_hash(variables):
    h = hashlib.sha256()
    for v in variables:
        a = np.ascontiguousarray(v.numpy())
        h.update(f"{a.shape}:{a.dtype.str}:".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def make_model(p):
    keras.backend.clear_session()
    keras.utils.set_random_seed(p['seed'])
    hidden = [keras.layers.Dense(w, activation=p['hidden_activation'], name=f'hidden_{i}')
              for i, w in enumerate(p['hidden'], 1)]
    model = keras.Sequential([keras.Input(shape=(28, 28)), keras.layers.Flatten(), *hidden,
                              keras.layers.Dense(10, activation=p['output_activation'], name='digits')])
    adam = keras.optimizers.get({'class_name': p['optimizer'], 'config': {'learning_rate': p['passes'][0]['learning_rate']}})
    model.compile(optimizer=adam, loss='sparse_categorical_crossentropy', metrics=['accuracy'], jit_compile=False)
    adam.build(model.trainable_variables)
    return model, hidden, adam


def batch_metrics(labels, probs):
    losses = keras.losses.sparse_categorical_crossentropy(labels, probs)
    correct = tf.equal(tf.argmax(probs, axis=1, output_type=tf.int32), tf.cast(labels, tf.int32))
    return tf.reduce_sum(losses), tf.reduce_sum(tf.cast(correct, tf.int32))


def validate(model, x, y, size):
    total_loss, correct = 0., 0
    for start in range(0, len(y), size):
        stop = start + size
        loss_sum, hits = batch_metrics(y[start:stop], model(x[start:stop], training=False))
        total_loss += float(loss_sum.numpy())
        correct += int(hits.numpy())
    return total_loss / len(y), correct / len(y)


def observe(network, hidden, model, adam, x, y):
    before = state_hash([*model.weights, *adam.variables])
    with tf.GradientTape() as tape:
        *activations, probabilities = network(x, training=False)
        loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, probabilities))
    variables = [v for layer in hidden for v in (layer.kernel, layer.bias)]
    grads = tape.gradient(loss, variables)
    result = []
    for i, (layer, act) in enumerate(zip(hidden, activations)):
        kernel, bias = [g.numpy().astype(np.float64) for g in grads[2*i:2*i+2]]
        square = np.square(kernel).sum() + np.square(bias).sum()
        result.append(dict(layer=i+1, width=layer.units, coordinates=kernel.size + bias.size,
                           gradient_rms=float(np.sqrt(square/(kernel.size + bias.size))),
                           kernel_rms=float(np.sqrt(np.mean(kernel**2))), bias_rms=float(np.sqrt(np.mean(bias**2))),
                           relu_zero_fraction=float(np.mean(act.numpy() == 0))))
    if not all(np.isfinite(r['gradient_rms']) for r in result):
        raise FloatingPointError('Non-finite gradient on fixed probe')
    if state_hash([*model.weights, *adam.variables]) != before:
        raise RuntimeError('Observation changed model or Adam state')
    return result


def train(folder, p, train_set, valid_set, dataset, label, key):
    x, y, ids = train_set
    vx, vy, _ = valid_set
    n = len(y)
    model, hidden, adam = make_model(p)
    parameters = sum(int(np.prod(v.shape)) for v in model.trainable_variables)
    save_json(folder/'model.json', dict(keras_model=model.get_config(), optimizer=keras.optimizers.serialize(adam),
              trainable_parameters=parameters, initial_weights_sha256=state_hash(model.weights)))

    # A dynamic leading dimension shares this graph across all full and final batches.
    @tf.function(input_signature=[tf.TensorSpec((None, 28, 28), tf.float32), tf.TensorSpec((None,), tf.int32)])
    def update(images, labels):
        with tf.GradientTape() as tape:
            probs = model(images, training=True)
            loss_sum, correct = batch_metrics(labels, probs)
            loss = loss_sum / tf.cast(tf.size(labels), loss_sum.dtype)
        adam.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss_sum, correct, tf.identity(adam.iterations)

    # Keep shuffle independent of weight initialization and probe selection.
    order_rng = np.random.default_rng(p['seed'])
    probe_n = p['probe_size']
    if probe_n:
        positions = np.random.default_rng(p['probe_seed']).choice(n, probe_n, replace=False)
        probe_x, probe_y = x[positions], y[positions]
        np.save(folder/'probe_mnist_ids.npy', ids[positions].astype('<i4'), allow_pickle=False)
        probe = keras.Model(model.inputs[0], [layer.output for layer in hidden] + [model.outputs[0]])
    elapsed = dict(train_seconds=0., validation_seconds=0., diagnostic_seconds=0.)
    iteration, seen, interval_n, interval_steps, interval_loss, interval_hits = 0, 0, 0, 0, 0., 0
    validation_steps = set(p['validation_steps'])
    history = []
    previous = None
    with ExitStack() as stack:
        metric_row = stack.enter_context(table(folder/'history.csv'))
        pass_row = stack.enter_context(table(folder/'passes.csv'))
        state_row = stack.enter_context(table(folder/'boundaries.csv'))
        if probe_n:
            probe_row = stack.enter_context(table(folder/'diagnostics.csv'))
        for traversal in p['passes']:
            epoch, batch, rate = (traversal[k] for k in ('epoch', 'batch_size', 'learning_rate'))
            start_step = iteration
            before = dict(weights_sha256=state_hash(model.weights), adam_sha256=state_hash(adam.variables),
                          optimizer_iterations=int(adam.iterations.numpy()))
            if previous is not None and before != previous:
                raise RuntimeError('Model, optimizer slots or iteration changed at traversal boundary')
            state_row(dict(epoch=epoch, boundary='start_before_lr_assignment', **before))
            adam.learning_rate.assign(rate)
            actual_lr = float(adam.learning_rate.numpy())
            tic = perf_counter()
            order = order_rng.permutation(n)
            elapsed['train_seconds'] += perf_counter() - tic
            used = 0
            for _ in range(traversal['updates']):
                tic = perf_counter()
                positions = order[used:used + batch]
                count = len(positions)
                loss_sum, hits, actual = update(x[positions], y[positions].astype(np.int32, copy=False))
                loss_sum, hits, actual = float(loss_sum.numpy()), int(hits.numpy()), int(actual.numpy())
                elapsed['train_seconds'] += perf_counter() - tic
                if actual != iteration + 1 or count == 0 or not np.isfinite(loss_sum):
                    raise RuntimeError(f'Unexpected update at step {actual}')
                iteration = actual
                used += count
                seen += count
                interval_n += count
                interval_steps += 1
                interval_loss += loss_sum
                interval_hits += hits
                if iteration not in validation_steps:
                    continue
                tic = perf_counter()
                val_loss, val_accuracy = validate(model, vx, vy, p['validation_batch_size'])
                elapsed['validation_seconds'] += perf_counter() - tic
                if not np.isfinite(val_loss):
                    raise FloatingPointError(f'Non-finite validation loss at step {iteration}')
                coordinates = dict(epoch=seen/n, step=iteration, processed_samples=seen,
                                   completed_passes=seen//n, samples_in_partial_pass=seen % n)
                if probe_n:
                    tic = perf_counter()
                    measurements = observe(probe, hidden, model, adam, probe_x, probe_y)
                    elapsed['diagnostic_seconds'] += perf_counter() - tic
                    for item in measurements:
                        probe_row(dict(**coordinates, probe_n=probe_n, **item))
                record = dict(**coordinates, traversal=epoch, batch_size=batch, learning_rate=actual_lr,
                              last_batch_samples=count, interval_samples=interval_n, interval_steps=interval_steps,
                              loss=interval_loss/interval_n, accuracy=interval_hits/interval_n,
                              val_loss=val_loss, val_accuracy=val_accuracy, **elapsed,
                              samples_per_second=seen/elapsed['train_seconds'], updates_per_second=iteration/elapsed['train_seconds'])
                metric_row(record)
                history.append(record)
                interval_n, interval_steps, interval_loss, interval_hits = 0, 0, 0., 0
                print(f"{label} | step {iteration} | samples {seen} | epoch {seen/n:.4f} | val_loss {val_loss:.5f}", flush=True)
            if used != traversal['samples']:
                raise RuntimeError(f'Incorrect traversal count in epoch {epoch}')
            pass_row(dict(traversal=epoch, first_step=start_step+1, last_step=iteration, batch_size=batch,
                          learning_rate=actual_lr, samples=used, last_batch_samples=count, full_pass=used == n,
                          ordered_train_ids_sha256=ids_hash(ids[order[:used]])))
            previous = dict(weights_sha256=state_hash(model.weights), adam_sha256=state_hash(adam.variables),
                            optimizer_iterations=int(adam.iterations.numpy()))
            state_row(dict(epoch=epoch, boundary='end', **previous))
    if [r['step'] for r in history] != p['validation_steps'] or interval_n:
        raise RuntimeError('Observation nodes do not match protocol')
    model.save(folder/'final.keras')  # Last update, including the very same Adam and its slots.
    final = history[-1]
    result = dict(state='complete', dataset=dataset, source_case=label, protocol_sha256=key,
                  trainable_parameters=parameters, hidden=p['hidden'], **previous,
                  completed_passes=seen//n, samples_in_partial_pass=seen % n, processed_samples=seen,
                  final=final, best_val_loss=min(history, key=lambda r: r['val_loss']),
                  best_val_accuracy=max(history, key=lambda r: r['val_accuracy']))
    save_json(folder/'result.json', result)
    return result
