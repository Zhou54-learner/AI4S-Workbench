"""E02-GN01 Track A: train, measure a saved checkpoint, or replot. No default experiment."""

from pathlib import Path

# 自主控制台：改训练参数后重新 train；只改测量参数时可复用同一训练目录。
TRAINING_EPOCHS = 5
TRAINING_BATCH_SIZE = 128
LEARNING_RATE = 0.001
TRAINING_SEED = 42
SAMPLING_SEED = 20261203
MEASUREMENT_BATCH_SIZES = (16, 32, 64, 128, 256, 512, 1024)
SAMPLING_REPEATS = 100
REFERENCE_GRADIENT_CHUNK_SIZE = 1024

CROSSCHECK_CHUNK_SIZE = 997     # 仅改变完整梯度的计算分块；应与上一个值不同
RELATIVE_NORM_FLOOR = 1e-12     # ||g_ref|| <= 此值时相对指标留空
SAVE_DRAW_GRADIENTS = False     # True 额外保存每次抽样的完整 float64 向量，仅在本地

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = HERE.parent / "runs" / "e02_gn01"
os.environ.setdefault("KERAS_HOME", str(ROOT / ".venv/.keras"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/.matplotlib"))
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import matplotlib
import numpy as np
import tensorflow as tf

from gradients import measure, variable_layout, weights_hash, write_json
from plots import render_plots

# 与 E01 已核验的划分对齐；训练种子变化不应改变数据划分。散列口径见 E01 results/environment.json。
SPLIT_SEED, N_TRAIN, N_VALID = 42, 54_000, 6_000
ARCHIVE_SHA = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
SPLIT_SHA = {"train": "f481d4cdc41f439e8a213d1b5a174a8c4b2ba97bbef9b1ca60927e66a6aca1e5",
             "validation": "cd3f09c832ec3bd61d7900a172131dd150399c087eabc9e18907a186bce8ed67"}


def training_settings():
    return dict(epochs=TRAINING_EPOCHS, batch_size=TRAINING_BATCH_SIZE, learning_rate=LEARNING_RATE,
                training_seed=TRAINING_SEED, optimizer="Adam", shuffle=True)


def measurement_settings():
    return dict(batch_sizes=list(MEASUREMENT_BATCH_SIZES), repeats=SAMPLING_REPEATS, sampling_seed=SAMPLING_SEED,
                reference_chunk_size=REFERENCE_GRADIENT_CHUNK_SIZE, crosscheck_chunk_size=CROSSCHECK_CHUNK_SIZE,
                reference_atol=1e-7, reference_rtol=1e-5, relative_norm_floor=RELATIVE_NORM_FLOOR,
                save_draw_gradients=SAVE_DRAW_GRADIENTS, rng="PCG64(SeedSequence([sampling_seed, batch_size]))",
                within_draw="uniform without replacement", between_draws="independent; overlap allowed",
                loss="SparseCategoricalCrossentropy(from_logits=False, reduction='sum_over_batch_size')",
                aggregation_dtype="float64", sample_sd_ddof=1, percentile_method="linear",
                index_space="zero-based training positions; original MNIST ID = split['train'][position]")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def new_run(stage):
    RUNS.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{stage}_", dir=RUNS))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(), logging.FileHandler(run / "run.log", encoding="utf-8")])
    logging.info("New %s directory: %s", stage, run)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    flags = ("TF_DETERMINISTIC_OPS", "TF_ENABLE_ONEDNN_OPTS", "CUDA_VISIBLE_DEVICES", "TF_NUM_INTRAOP_THREADS",
             "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS", "PYTHONHASHSEED")
    write_json(run / "environment.json", dict(started_utc=datetime.now(timezone.utc).isoformat(),
               python=sys.version, platform=platform.platform(), machine=platform.machine(), tensorflow=tf.__version__,
               keras=keras.__version__, numpy=np.__version__, matplotlib=matplotlib.__version__, backend=keras.backend.backend(),
               float_policy=keras.mixed_precision.global_policy().name, devices=[d.name for d in tf.config.list_logical_devices()],
               flags={k: os.getenv(k) for k in flags}, git_commit=revision.stdout.strip() or None,
               source_sha256={p.name: file_hash(p) for p in sorted(HERE.glob("*.py"))}))
    return run


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def e01_indices():
    permutation = np.random.default_rng(SPLIT_SEED).permutation(N_TRAIN + N_VALID).astype("int32")
    return {"train": permutation[:N_TRAIN], "validation": permutation[N_TRAIN:]}


def check_split(split):
    for key, expected in SPLIT_SHA.items():
        ids = split[key]
        if ids.dtype.kind not in "iu" or ids.shape != ((N_TRAIN if key == "train" else N_VALID),):
            raise ValueError(f"Unexpected {key} indices")
        actual = hashlib.sha256(ids.astype("<i4", copy=False).tobytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{key} indices differ from E01")


def mnist_arrays(*index_sets):
    # 只读本地缓存的两个训练成员；不下载、不读取 x_test/y_test。
    path = Path(os.environ["KERAS_HOME"]) / "datasets/mnist.npz"
    if not path.is_file() or file_hash(path) != ARCHIVE_SHA:
        raise ValueError("Expected the verified E01 MNIST archive in KERAS_HOME/datasets/mnist.npz")
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
    return [(x[ids].astype("float32") / 255.0, y[ids]) for ids in index_sets]


def fit_checkpoint(run, train, valid, cfg, dataset):
    """Only this function trains. Always starts from a new E01 ReLU MLP."""
    logging.info("Training from initialization: %s, n=%d, validation=%d, %s", dataset, len(train[1]), len(valid[1]), cfg)
    keras.backend.clear_session()
    keras.utils.set_random_seed(cfg["training_seed"])
    model = keras.Sequential([keras.Input(shape=(28, 28)), keras.layers.Flatten(),
                              keras.layers.Dense(128, activation="relu"), keras.layers.Dense(64, activation="relu"),
                              keras.layers.Dense(10, activation="softmax")])
    variable_layout(model)
    init_hash = weights_hash(model)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(*train, validation_data=valid, epochs=cfg["epochs"], batch_size=cfg["batch_size"],
                        shuffle=cfg["shuffle"], verbose=2)
    steps = int(model.optimizer.iterations.numpy())
    if len(history.epoch) != cfg["epochs"] or steps != cfg["epochs"] * ((len(train[1]) - 1) // cfg["batch_size"] + 1):
        raise RuntimeError("Training did not finish the configured epochs and updates")
    with (run / "training_history.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", *history.history])
        writer.writerows((epoch, *values) for epoch, values in enumerate(zip(*history.history.values()), start=1))
    model.save(run / "checkpoint.keras")  # Final epoch, NOT best validation epoch.
    checkpoint = dict(dataset=dataset, training=cfg, train_n=len(train[1]), validation_n=len(valid[1]),
                      epochs_completed=len(history.epoch), optimizer_updates=steps, initial_weights_sha256=init_hash,
                      weights_sha256=weights_hash(model), checkpoint_sha256=file_hash(run / "checkpoint.keras"))
    write_json(run / "checkpoint.json", checkpoint)
    logging.info("Saved final epoch %d, %d updates, weights SHA-256 %s", len(history.epoch), steps, checkpoint["weights_sha256"])


def load_frozen(run, dataset):
    info = read_json(run / "checkpoint.json")
    path = run / "checkpoint.keras"
    if info["dataset"] != dataset or file_hash(path) != info["checkpoint_sha256"]:
        raise ValueError("Wrong dataset or checkpoint file hash")
    model = keras.models.load_model(path, compile=False)  # No optimizer; keep trainable_variables watchable.
    variable_layout(model)
    if weights_hash(model) != info["weights_sha256"]:
        raise ValueError("Reloaded weights differ from those at the end of training")
    return model, info


def train_stage(run):
    cfg = training_settings()
    if cfg["epochs"] < 1 or cfg["batch_size"] < 1 or not np.isfinite(cfg["learning_rate"]) or cfg["learning_rate"] <= 0:
        raise ValueError("Epochs, training batch size and learning rate must be positive")
    write_json(run / "config.json", dict(stage="train", dataset="mnist", training=cfg, split_seed=SPLIT_SEED,
                                        dataset_sha256=ARCHIVE_SHA, split_sha256_le_i32=SPLIT_SHA))
    ids = e01_indices()
    check_split(ids)
    np.savez(run / "split.npz", **ids)
    train, valid = mnist_arrays(ids["train"], ids["validation"])
    fit_checkpoint(run, train, valid, cfg, "mnist")


def measure_stage(run, training_run):
    model, info = load_frozen(training_run, "mnist")
    cfg = measurement_settings()
    write_json(run / "config.json", dict(stage="measure", dataset="mnist", n=info["train_n"], training_run=training_run.name,
               checkpoint=info, measurement=cfg, dataset_sha256=ARCHIVE_SHA, split_sha256_le_i32=SPLIT_SHA))
    with np.load(training_run / "split.npz", allow_pickle=False) as split:
        check_split(split)
        (train,) = mnist_arrays(split["train"])
    measure(model, *train, run, cfg, info["weights_sha256"])
    render_plots(run, run / "figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("train", help="Train from initialization and stop after saving the checkpoint")
    commands.add_parser("measure", help="Measure one existing E02 training checkpoint").add_argument("training_run", type=Path)
    commands.add_parser("plot", help="Replot completed measurements in a NEW directory").add_argument("measurement_run", type=Path)
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    run = new_run(args.command)
    try:
        if args.command == "train":
            train_stage(run)
        elif args.command == "measure":
            if not (args.training_run / "COMPLETE").is_file():
                raise ValueError("Select a completed E02 training directory")
            measure_stage(run, args.training_run)
        else:
            source = args.measurement_run
            if not (source / "MEASURED").is_file() or read_json(source / "config.json")["stage"] != "measure":
                raise ValueError("Select a measurement directory with the MEASURED marker")
            write_json(run / "config.json", dict(stage="plot", source=source.name))
            render_plots(source, run / "figures")
        (run / "COMPLETE").touch(exist_ok=False)
        logging.info("Completed: %s", run)
    except Exception:
        logging.exception("Run incomplete; original files preserved")
        raise


if __name__ == "__main__":
    main()
