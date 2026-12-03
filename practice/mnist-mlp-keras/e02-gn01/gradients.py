"""E02-GN01: read-only gradient measurements. No training or optimizer in this module."""

import csv
import hashlib
import json
import logging

import keras
import numpy as np
import tensorflow as tf


LOSS = keras.losses.SparseCategoricalCrossentropy(from_logits=False, reduction="sum_over_batch_size")
SHAPES = [(784, 128), (128,), (128, 64), (64,), (64, 10), (10,)]


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def variable_layout(model):
    variables = model.trainable_variables
    if [tuple(v.shape) for v in variables] != SHAPES:
        raise ValueError("Expected six trainable E01 kernel/bias tensors (109386 coordinates)")
    layout, offset = [], 0
    for v in variables:
        end = offset + int(np.prod(v.shape))
        layout.append(dict(variable=v.path, shape=list(v.shape), dtype=str(v.dtype), start=offset, stop=end))
        offset = end
    return layout


def weights_hash(model):
    h = hashlib.sha256()
    for v in model.weights:  # Includes non-trainable model weights, if any; not optimizer slots.
        a = np.ascontiguousarray(v.numpy())
        h.update(f"{a.shape}:{a.dtype.str}:".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def batch_gradient(model, x_batch, y_batch):
    """One mean loss -> six gradients in trainable_variables order -> one float64 vector."""
    with tf.GradientTape() as tape:
        probabilities = model(x_batch, training=False)
        loss = LOSS(y_batch, probabilities)
    tensors = tape.gradient(loss, model.trainable_variables)
    if not tensors or any(g is None for g in tensors):
        raise ValueError("A gradient is missing; variables must stay trainable and connected to the loss")
    flat = tf.concat([tf.reshape(g, [-1]) for g in tensors], axis=0).numpy().astype(np.float64)
    if not np.isfinite(flat).all():
        raise FloatingPointError("Non-finite gradient; not a valid measurement")
    return flat


def reference_gradient(model, x, y, chunk_size):
    """Each chunk supplies a MEAN; weight it by the number of examples actually used."""
    if len(x) != len(y) or len(x) == 0 or chunk_size < 1:
        raise ValueError("Invalid reference data or chunk size")
    total = np.zeros(model.count_params(), dtype=np.float64)
    for start in range(0, len(y), chunk_size):
        stop = min(start + chunk_size, len(y))
        total += (stop - start) * batch_gradient(model, x[start:stop], y[start:stop])
    return total / len(y)


def sample_indices(n, size, repeats, seed):
    # One stream per B, independent of training and of the order of the other groups.
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, size])))
    return np.stack([rng.choice(n, size=size, replace=False) for _ in range(repeats)]).astype(np.int32)


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(mean=float(a.mean()), sample_sd=float(a.std(ddof=1)) if len(a) > 1 else None,
                median=float(np.median(a)), p95=float(np.percentile(a, 95, method="linear")),
                rmse=float(np.sqrt(np.mean(np.square(a)))))


def relative(error, reference_norm, floor):
    return error / reference_norm if reference_norm > floor else None


def measure(model, x, y, run, cfg, expected_hash):
    """Caller supplies one reloaded checkpoint and its saved digest for the entire run."""
    sizes, repeats, n = cfg["batch_sizes"], cfg["repeats"], len(y)
    chunk, other = cfg["reference_chunk_size"], cfg["crosscheck_chunk_size"]
    floor = cfg["relative_norm_floor"]
    if not sizes or len(set(sizes)) != len(sizes) or not all(1 <= b <= n for b in sizes):
        raise ValueError("Use distinct batch sizes between 1 and the training-set size")
    if repeats < 1 or cfg["sampling_seed"] < 0 or floor < 0:
        raise ValueError("Invalid repeats, sampling seed or relative norm floor")
    if min(chunk, other) < 1 or min(n, chunk) == min(n, other):
        raise ValueError("Use two different effective reference chunk sizes")
    write_json(run / "gradient_layout.json", variable_layout(model))

    def check_weights(stage):
        actual = weights_hash(model)
        with (run / "weights.csv").open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["stage", "weights_sha256", "matches_checkpoint"])
            writer.writerow([stage, actual, actual == expected_hash])
        if actual != expected_hash:
            raise RuntimeError(f"Model weights changed at {stage}; see weights.csv")

    check_weights("before_reference")
    logging.info("Computing reference on all %d training samples, chunk size %d", n, chunk)
    ref = reference_gradient(model, x, y, chunk)
    check_weights("after_reference")
    logging.info("Recomputing reference with chunk size %d before sampling", other)
    alt = reference_gradient(model, x, y, other)
    check_weights("after_crosscheck")
    norm, alt_norm, delta = map(float, (np.linalg.norm(ref), np.linalg.norm(alt), np.linalg.norm(ref - alt)))
    limit = cfg["reference_atol"] + cfg["reference_rtol"] * max(norm, alt_norm)
    partitions = [dict(chunk_size=c, chunks=(n + c - 1) // c, last=(n - 1) % c + 1) for c in (chunk, other)]
    write_json(run / "reference_check.json", dict(n=n, partitions=partitions, reference_norm=norm,
               crosscheck_norm=alt_norm, difference_l2=delta, tolerance_l2=limit, passed=delta <= limit,
               relative_defined=norm > floor))
    np.save(run / "reference_gradient.npy", ref)
    logging.info("Reference L2=%.12g; cross-chunk difference %.5g (limit %.5g)", norm, delta, limit)
    if delta > limit:
        raise ArithmeticError("Reference gradients disagree; stopped before drawing any samples")
    if norm <= floor:
        logging.warning("Reference norm <= floor: relative metrics will be blank, not divided by epsilon")

    with (run / "draws.csv").open("x", newline="", encoding="utf-8") as raw, \
         (run / "summary.csv").open("x", newline="", encoding="utf-8") as summary:
        writer = csv.writer(raw)
        writer.writerow(["batch_size", "draw", "abs_error", "rel_error"])
        summary_writer = None
        for b in sizes:
            ids = sample_indices(n, b, repeats, cfg["sampling_seed"])
            np.save(run / f"indices_B{b}.npy", ids)  # rows are draw 1..R; values index x_train, not x_full
            vectors = None
            if cfg["save_draw_gradients"]:
                vectors = np.lib.format.open_memmap(run / f"gradients_B{b}.npy", mode="w+",
                                                    dtype=np.float64, shape=(repeats, ref.size))
            errors, gradient_sum = [], np.zeros_like(ref)
            for draw, positions in enumerate(ids, start=1):
                g = batch_gradient(model, x[positions], y[positions])
                error = float(np.linalg.norm(g - ref))
                writer.writerow([b, draw, error, relative(error, norm, floor)])
                errors.append(error)
                gradient_sum += g
                if vectors is not None:
                    vectors[draw - 1] = g
            raw.flush()
            if vectors is not None:
                vectors.flush()
                del vectors
            check_weights(f"after_B{b}")
            mean_gradient = gradient_sum / repeats
            np.save(run / f"mean_gradient_B{b}.npy", mean_gradient)
            mean_distance = float(np.linalg.norm(mean_gradient - ref))
            absolute = stats(errors)
            rel_errors = relative(np.asarray(errors), norm, floor)
            rel_stats = stats(rel_errors) if rel_errors is not None else dict.fromkeys(absolute)
            row = dict(batch_size=b, repeats=repeats, reference_norm=norm,
                       **{f"abs_{k}": v for k, v in absolute.items()}, **{f"rel_{k}": v for k, v in rel_stats.items()},
                       mean_gradient_abs_error=mean_distance, mean_gradient_rel_error=relative(mean_distance, norm, floor))
            if summary_writer is None:
                summary_writer = csv.DictWriter(summary, fieldnames=list(row))
                summary_writer.writeheader()
            summary_writer.writerow(row)
            summary.flush()
            logging.info("B=%d: %d draws saved; weights match checkpoint", b, repeats)
    check_weights("after_all_draws")
    (run / "MEASURED").touch(exist_ok=False)  # raw tables closed and verified; replot even if plotting is interrupted
