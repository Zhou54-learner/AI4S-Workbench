"""E01: paired CPU training on the original MNIST train/validation split only."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".venv/.keras"))
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_DETERMINISTIC_OPS"] = "1"

import keras
import numpy as np
import tensorflow as tf

from compare_tracks import METRICS, compare_seed42

SEEDS = (42, 43, 44, 45, 46)
FIXED = dict(zip(("F1", "F2", "F3", "F4", "F5"), (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)))
STRATEGIES = (*FIXED, "S01", "S02", "S03", "S04")
EPOCHS, BATCH, NTRAIN, SPLIT_SEED = 10, 128, 54_000, 42
STEPS = (NTRAIN + BATCH - 1) // BATCH
NPZ_SHA = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
FIELDS = ("seed", "strategy", "epoch", *METRICS, "learning_rate", "train_seconds",
          "epoch_seconds", "adam_iterations", "init_sha256", "order_sha256")


def array_hash(arrays, dtype):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
    return h.hexdigest()


def load_split():
    # Same Keras archive; np.load reads only the two named training members.
    path = keras.utils.get_file("mnist.npz", "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
                               file_hash=NPZ_SHA, cache_dir=os.environ["KERAS_HOME"])
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == NPZ_SHA
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
    assert x.shape == (60_000, 28, 28) and y.shape == (60_000,)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(x)).astype("int32")
    tr, va = perm[:NTRAIN], perm[NTRAIN:]
    assert np.array_equal(np.sort(perm), np.arange(len(x)))
    return (x[tr].astype("float32") / 255.0, y[tr], tr), (x[va].astype("float32") / 255.0, y[va]), va


def schedules(key):
    if key in FIXED:
        return []
    if key == "S02":
        return [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.1,
                                                 patience=2, min_delta=0.001, min_lr=0.0001)]
    switch = {"S01": 3, "S03": 5, "S04": 3}[key]

    def rate(epoch, current):  # Keras passes a zero-based epoch index here.
        if key == "S04" and epoch == 9:
            return 0.0001
        return 0.01 if epoch < switch else 0.001

    return [keras.callbacks.LearningRateScheduler(rate)]


class AuditedMLP(keras.Sequential):
    """Pass images/labels unchanged to Keras; retain the IDs actually seen, in order."""

    def train_step(self, data):
        (images, ids), labels = data
        offset = tf.cast(self.optimizer.iterations % STEPS, tf.int32) * BATCH
        self.order_buffer[offset:offset + tf.size(ids)].assign(ids)
        return super().train_step((images, labels))


def build_model(key, init_seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(init_seed)
    model = AuditedMLP([keras.Input(shape=(28, 28)), keras.layers.Flatten(),
                        keras.layers.Dense(128, activation="relu"), keras.layers.Dense(64, activation="relu"),
                        keras.layers.Dense(10, activation="softmax")])
    model.order_buffer = tf.Variable(tf.fill([NTRAIN], -1), trainable=False, dtype=tf.int32)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=FIXED.get(key, 0.01)),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    assert model.count_params() == 109_386 and int(model.optimizer.iterations.numpy()) == 0
    return model


class RecordEpoch(keras.callbacks.Callback):
    def __init__(self, seed, key, initial, sorted_ids, emit):
        super().__init__()
        self.seed, self.key, self.initial, self.sorted_ids, self.emit = seed, key, initial, sorted_ids, emit

    def on_epoch_begin(self, epoch, logs=None):
        # The schedule callback runs first. A plateau decision from last epoch is now effective.
        self.rate = float(self.model.optimizer.learning_rate.numpy())
        self.start = time.perf_counter()

    def on_test_begin(self, logs=None):  # In fit(), this hook marks the start of VALIDATION only.
        self.train_seconds = time.perf_counter() - self.start

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.perf_counter() - self.start
        ids = self.model.order_buffer.numpy()
        steps = int(self.model.optimizer.iterations.numpy())
        assert steps == (epoch + 1) * STEPS and np.array_equal(np.sort(ids), self.sorted_ids)
        self.emit(dict(seed=self.seed, strategy=self.key, epoch=epoch+1, **{k: float(logs[k]) for k in METRICS},
                       learning_rate=self.rate, train_seconds=self.train_seconds, epoch_seconds=elapsed,
                       adam_iterations=steps, init_sha256=self.initial, order_sha256=array_hash([ids], "<i4")))


def run_one(key, init_seed, order_seed, train, valid, emit):
    model = build_model(key, init_seed)
    init_hash = array_hash((w.numpy() for w in model.trainable_weights), "<f4")
    x, y, ids = train
    recorder = RecordEpoch(init_seed, key, init_hash, np.sort(ids), emit)
    # Separate controls: fixed split, initialized weights, then the Keras array-adapter shuffle.
    tf.random.set_seed(order_seed)
    model.fit((x, ids), y, validation_data=valid, batch_size=BATCH, epochs=EPOCHS, shuffle=True,
              callbacks=[*schedules(key), recorder], verbose=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or (42 in args.seeds and args.seeds[0] != 42):
        parser.error("Use distinct seeds; when included, 42 must run first.")
    tf.config.experimental.enable_op_determinism()
    assert keras.backend.backend() == "tensorflow" and not tf.config.list_logical_devices("GPU")
    cache = HERE / "runs"
    cache.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="e01_", dir=cache))
    print("Run directory:", run, flush=True)
    train, valid, va = load_split()
    env = {k: os.environ.get(k) for k in ("KERAS_BACKEND", "CUDA_VISIBLE_DEVICES", "TF_DETERMINISTIC_OPS",
           "TF_ENABLE_ONEDNN_OPTS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS", "PYTHONHASHSEED")}
    meta = dict(started_utc=datetime.now(timezone.utc).isoformat(), seeds=args.seeds, strategies=STRATEGIES,
                source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                train_script_sha256_lf=hashlib.sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest(),
                python=sys.version, uv_managed_base="uv" in Path(sys.base_prefix).parts, in_venv=sys.prefix != sys.base_prefix,
                os=platform.platform(), machine=platform.machine(), cpu=platform.processor(), logical_cpus=os.cpu_count(),
                tensorflow=tf.__version__, keras=keras.__version__, numpy=np.__version__, floatx=keras.config.floatx(),
                devices=[d.name for d in tf.config.list_logical_devices()], tf_op_determinism_requested=True, env=env,
                intra_threads=tf.config.threading.get_intra_op_parallelism_threads(),
                inter_threads=tf.config.threading.get_inter_op_parallelism_threads(), jit_compile=False,
                npz_sha256=NPZ_SHA, split_seed=SPLIT_SEED, train_n=len(train[1]), validation_n=len(va),
                train_indices_sha256_le_i32=array_hash([train[2]], "<i4"), val_indices_sha256_le_i32=array_hash([va], "<i4"))
    (run / "environment.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    epochs = run / "epochs.csv"
    with epochs.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        for seed in args.seeds:
            reference = {}
            for key in STRATEGIES:
                def emit(row):
                    writer.writerow(row)
                    f.flush()  # Even a partial run remains available for inspection.
                    pair = row["init_sha256"], row["order_sha256"]
                    assert reference.setdefault(row["epoch"], pair) == pair, "Unpaired initialization or batches"

                print(f"Training seed={seed} {key}", flush=True)
                run_one(key, seed, seed, train, valid, emit)
            if seed == 42:
                compare_seed42(epochs, run / "dual_track.csv")
    print("Completed:", run, flush=True)


if __name__ == "__main__":
    main()
