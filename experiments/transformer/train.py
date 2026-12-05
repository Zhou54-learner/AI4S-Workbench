"""Train with masked CE. Fixed-budget experiments use the LAST epoch, never test for selection."""

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import tensorflow as tf
from common import config, new_run, rows, save, setup
from models import build
from worlds import bundle, pack, save_bundle


def masked(y, logits):
    ok = y >= 0
    ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.maximum(y, 0), logits=logits)
    return (
        tf.reduce_sum(tf.where(ok, ce, 0.0)),
        tf.reduce_sum(tf.cast(ok, tf.float32)),
        tf.reduce_sum(tf.cast(ok & (tf.argmax(logits, -1, output_type=tf.int32) == y), tf.float32)),
    )


def train_steps(model, lr):
    opt = tf.keras.optimizers.Adam(learning_rate=lr)

    @tf.function(reduce_retracing=True)
    def step(inputs, y):
        with tf.GradientTape() as tape:
            l, n, a = masked(y, model(inputs, training=True))
            loss = l / n
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return tf.stack([l, n, a])

    @tf.function(reduce_retracing=True)
    def score(inputs, y):
        return tf.stack(masked(y, model(inputs, training=False)))

    return step, score


def batch(x, y, idx):
    return tuple(tf.convert_to_tensor(v[idx]) for v in x), tf.convert_to_tensor(y[idx])


def epoch(fn, x, y, order, size):
    sums = np.zeros(3)
    for i in range(0, len(order), size):
        sums += fn(*batch(x, y, order[i : i + size])).numpy()
    return float(sums[0] / sums[1]), float(sums[2] / sums[1])


def data_for(task, cfg):
    spec = cfg[task]
    pools, sets = bundle(spec, cfg["split_seed"])
    return spec, pools, sets


def opts(cfg, kind):
    return dict(cfg[kind if kind in ("single", "multi") else "transformer"])


def diagnostics(cfg, seed, path, spec, sets):
    from evaluation import predict, metric

    c = opts(cfg, "transformer")
    d = cfg["diagnostic"]
    tiny = sets["train"][: d["tiny_n"]]
    x, y = pack(tiny)
    model = build("transformer", spec["n"], spec["m"], c, cfg["evaluation"]["long_lengths"][1])
    step, score = train_steps(model, c["lr"])
    tx, ty = batch(x, y, slice(None))
    before = float(score(tx, ty)[0] / (y >= 0).sum())
    log = []
    for i in range(1, d["max_steps"] + 1):
        step(tx, ty)
        if i == 1 or i % 10 == 0 or i == d["max_steps"]:
            l, n, a = score(tx, ty).numpy()
            log.append(dict(step=i, loss=float(l / n), teacher_token=float(a / n)))
            if (
                a / n >= d["threshold"]
                and metric(tiny, predict(model, tiny, "ar"))["sequence_acc"] >= d["threshold"]
            ):
                break
    rows(path / "tiny.csv", log)
    ar = metric(tiny, predict(model, tiny, "ar"))
    # Variable-length smoke: finite update, validation forward and prediction with no gold prefix.
    sx, sy = pack(sets["train"][: d["smoke_n"]])
    smoke = step(*batch(sx, sy, slice(None))).numpy()
    vs = sets["val"][: d["smoke_n"]]
    predicted = predict(model, vs, "ar")
    assert all(len(v) == len(e.ops) for e, v in zip(vs, predicted, strict=True))
    res = dict(
        seed=seed,
        training_examples=len(tiny),
        initial_ce=before,
        last=log[-1],
        free_running=ar,
        mixed_train_tokens=int(smoke[1]),
        validation_smoke=len(vs),
        smoke_loss=float(smoke[0] / smoke[1]),
    )
    save(path / "diagnostic.json", res)
    if (
        not np.isfinite(smoke).all()
        or log[-1]["teacher_token"] < d["threshold"]
        or ar["sequence_acc"] < d["threshold"]
    ):
        raise RuntimeError("tiny/smoke gate not passed; retained diagnostics")
    print("PASS tiny/smoke", res, flush=True)


def run(args):
    cfg = config(args.config)
    env = setup(cfg, args.seed)
    path = new_run(f"{args.task}-{args.kind}-{args.seed}")
    print(path, flush=True)
    save(path / "environment.json", env)
    save(path / "config.json", cfg)
    spec, pools, sets = data_for(args.task, cfg)
    save_bundle(path / "split", pools, sets)
    c = opts(cfg, args.kind)
    final = args.kind.startswith("final-")
    if final:
        c["epochs"] = cfg["evaluation"]["control_epochs"]
    if args.kind == "diagnostic":
        diagnostics(cfg, args.seed, path, spec, sets)
        return
    if (args.task == "seq") != (args.kind not in ("single", "multi")):
        raise ValueError("task/model mismatch")
    if args.task == "seq":
        import json

        if not args.gate:
            raise ValueError("run diagnostic first and pass its directory via --gate")
        gate = Path(args.gate)
        proof = json.loads((gate / "diagnostic.json").read_text())
        threshold = cfg["diagnostic"]["threshold"]
        if (
            json.loads((gate / "config.json").read_text("utf-8-sig")) != cfg
            or proof["last"]["teacher_token"] < threshold
            or proof["free_running"]["sequence_acc"] < threshold
            or not np.isfinite(proof["smoke_loss"])
        ):
            raise ValueError("invalid diagnostic or configuration mismatch")
        save(path / "gate.json", proof)
    model = build(args.kind, spec["n"], spec["m"], c, cfg["evaluation"]["long_lengths"][1])
    step, score = train_steps(model, c["lr"])
    train, val = sets["train"], sets["val"]
    x, y = pack(train)
    vx, vy = pack(val)
    if final:
        y = np.asarray([[e.target[-1]] for e in train], "int32")
        vy = np.asarray([[e.target[-1]] for e in val], "int32")
    rng = np.random.default_rng(args.seed)
    hist = []
    begin = perf_counter()
    for ep in range(1, c["epochs"] + 1):
        l, a = epoch(step, x, y, rng.permutation(len(y)), c["batch"])
        vl, va = epoch(score, vx, vy, np.arange(len(vy)), c["batch"])
        if not np.isfinite([l, a, vl, va]).all():
            raise ValueError("non-finite training log")
        hist.append(
            dict(
                epoch=ep,
                train_ce=l,
                train_token_acc=a,
                val_ce=vl,
                val_token_acc=va,
                elapsed_s=perf_counter() - begin,
            )
        )
        rows(path / "history.csv", hist)
    info = dict(
        task=args.task,
        kind=args.kind,
        seed=args.seed,
        selection="last epoch, fixed budget",
        options=c,
        params=model.count_params(),
        train_examples=len(y),
        val_examples=len(vy),
        train_seconds=hist[-1]["elapsed_s"],
        updates=c["epochs"] * ((len(y) + c["batch"] - 1) // c["batch"]),
    )
    save(path / "training.json", info)
    model.save_weights(path / "model.weights.h5")
    print(info, flush=True)
    from evaluation import evaluate

    evaluate(model, args.kind, cfg, path, pools, sets)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["a", "b", "seq"])
    p.add_argument(
        "kind",
        choices=[
            "single",
            "multi",
            "diagnostic",
            "transformer",
            "final-pe",
            "final-set",
            "mlp",
            "lstm",
        ],
    )
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--config")
    p.add_argument("--gate")
    run(p.parse_args())
