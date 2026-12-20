"""E05-1: prescribed gradients, then independent NumPy replay (also used on training snapshots)."""
import numpy as np

RULES = ('sgd', 'momentum', 'adam')
TOL = dict(atol=2e-9, rtol=2e-6)


def adam_step(w, g, m, v, step, cfg):
    """Keras Adam without AMSGrad, weighting, clipping or accumulation. No calls to Keras."""
    b1, b2 = cfg['beta_1'], cfg['beta_2']
    # Powers use the cast beta; e.g. 1-beta_2 in the moment update is cast *after* subtraction.
    power = lambda b: np.float32(float(np.float32(b)) ** step)
    alpha = np.float32(cfg['learning_rate']) * np.sqrt(1 - power(b2)) / (1 - power(b1))
    m = m + (g - m) * np.float32(1 - b1)
    v = v + (g*g - v) * np.float32(1 - b2)
    change = -(m * alpha) / (np.sqrt(v) + np.float32(cfg['epsilon']))
    return w + change, m, v, change


def measure(adam_config):
    import keras
    import tensorflow as tf
    rows, initial = [], {}
    for rule in RULES:
        for history in ('A', 'B'):
            w = tf.Variable([0., 0.], dtype=tf.float32)
            opt = (keras.optimizers.deserialize(adam_config) if rule == 'adam' else
                   keras.optimizers.SGD(learning_rate=.001, momentum=.9 if rule == 'momentum' else 0., nesterov=False))
            opt.build([w])
            origin = w.numpy()
            initial[rule + '/' + history] = dict(parameter=origin.tolist(), dtype=w.dtype.name,
                optimizer=keras.optimizers.serialize(opt),
                variables=[dict(name=s.name, dtype=str(s.dtype), value=s.numpy().tolist()) for s in opt.variables])
            for t in range(1, 9):
                g = tf.constant([1., -.1 if history == 'B' and t < 5 else .1], dtype=w.dtype)
                before = w.numpy()
                opt.apply_gradients([(g, w)])
                after = w.numpy()
                row = dict(rule=rule, history=history, step=int(opt.iterations))
                pairs = dict(g=g.numpy(), before=before, after=after, delta=after-before, displacement=after-origin,
                             velocity=opt.momentums[0].numpy() if rule == 'momentum' else None,
                             m=opt._momentums[0].numpy() if rule == 'adam' else None,
                             v=opt._velocities[0].numpy() if rule == 'adam' else None)
                for key, pair in pairs.items():
                    for i in range(2):
                        row[f'{key}{i+1}'] = float(pair[i]) if pair is not None else ''
                rows.append(row)
    return rows, initial


def replay(rows, initial):
    """Start each replay at zero. No measured state is fed back to the calculation."""
    if len(rows) != 48:
        raise ValueError('Expected 6 x 8 events')
    checks = []
    for rule in RULES:
        for history in ('A', 'B'):
            start = initial[rule + '/' + history]
            config = start['optimizer']['config']
            slots = start['variables']
            if (start['parameter'] != [0., 0.] or start['dtype'] != 'float32' or slots[0]['value'] != 0
                    or any(np.any(s['value']) for s in slots[2:]) or len(slots) != 2 + RULES.index(rule)
                    or slots[1]['value'] != config['learning_rate'] or config['learning_rate'] != float(np.float32(.001))):
                raise ValueError('Unexpected initial state')
            if rule != 'adam' and (config['nesterov'] or config['momentum'] != (.9 if rule == 'momentum' else 0.)):
                raise ValueError('Unexpected SGD configuration')
            w = m = v = velocity = np.zeros(2, dtype=np.float32)
            errors = {k: 0. for k in ('before', 'after', 'delta', 'displacement', 'state')}
            series = [r for r in rows if (r['rule'], r['history']) == (rule, history)]
            for t, row in zip(range(1, 9), series, strict=True):
                if int(row['step']) != t:
                    raise ValueError('Wrong iteration')
                g = np.array([1., -.1 if history == 'B' and t <= 4 else .1], dtype=np.float32)
                before = w
                expected = dict(g=g, before=w, velocity=None, m=None, v=None)
                if rule == 'adam':
                    w, m, v, _ = adam_step(w, g, m, v, t, config)
                    expected.update(m=m, v=v)
                else:
                    velocity = np.float32(config['momentum'])*velocity - np.float32(config['learning_rate'])*g
                    w = w + velocity
                    if rule == 'momentum':
                        expected.update(velocity=velocity)
                expected.update(after=w, delta=w-before, displacement=w)
                for k, pair in expected.items():
                    actual = [row[k+'1'], row[k+'2']]
                    if pair is None:
                        if actual != ['', '']:
                            raise ValueError(f'Unexpected {k} slot')
                        continue
                    data = np.array(actual, dtype=float)
                    if k == 'g':
                        np.testing.assert_array_equal(data, g)
                        continue
                    np.testing.assert_allclose(data, pair, **TOL, err_msg=f'{rule}/{history}/{t}/{k}')
                    field = k if k in errors else 'state'
                    errors[field] = max(errors[field], float(np.max(np.abs(data-pair))))
            checks.append(dict(rule=rule, history=history, events=len(series), max_abs=errors, mismatches=[]))
    return checks
