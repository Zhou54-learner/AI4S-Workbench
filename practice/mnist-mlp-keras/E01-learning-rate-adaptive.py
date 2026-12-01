import argparse
import csv
import tempfile
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers

parser = argparse.ArgumentParser(description="Train the MNIST MLP.")
parser.add_argument("--linear", action="store_true", help="Train model B without hidden ReLU.")
parser.add_argument(
    "--baseline-history", type=Path,
    help="Optional ReLU history CSV for the linear comparison; defaults to the archived baseline.",
)
args = parser.parse_args()
if args.baseline_history is not None and not args.linear:
    parser.error("--baseline-history requires --linear")
suffix = "_linear" if args.linear else ""

seed = 42
keras.utils.set_random_seed(seed)

(x_full, y_full), (x_test, y_test) = keras.datasets.mnist.load_data()

# 只打乱原始训练集的索引。用同一组索引取图片和标签，保持配对。
indices = np.random.default_rng(seed).permutation(len(x_full))
train_indices = indices[:54_000]
val_indices = indices[54_000:]

# 只归一化图片，标签仍是 0～9 的整数。
x_train = x_full[train_indices].astype("float32") / 255.0
y_train = y_full[train_indices]
x_val = x_full[val_indices].astype("float32") / 255.0
y_val = y_full[val_indices]

# 测试集原样保留，不传给模型。
print(f"训练集：{len(x_train):,}，验证集：{len(x_val):,}，测试集：{len(x_test):,}（仅保留）")

experiment_dir = Path(__file__).resolve().parent
baseline_history_path = (
    args.baseline_history.resolve() if args.baseline_history is not None
    else experiment_dir / "results" / "training_history.csv"
)

if args.linear:
    model = keras.Sequential([
        keras.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation="linear"),
        layers.Dense(64, activation="linear"),
        layers.Dense(10, activation="softmax"),
    ])

    # 读取模型 A 的真实训练历史，不重新训练 A。
    print(f"ReLU 对照历史（只读）：{baseline_history_path}")
    with baseline_history_path.open(newline="", encoding="utf-8") as file:
        relu_history = list(csv.DictReader(file))
    relu_epochs = [int(row["epoch"]) for row in relu_history]
else:
    model = keras.Sequential([
        keras.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])

# 学习率调度参数
initial_lr = 0.01

lr_callback = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    mode="min",
    factor=0.1,
    patience=2,
    min_delta=0.001,
    min_lr=0.0001,
    verbose=1,
)

lr_used = []


def record_lr(epoch, logs=None):
    lr = float(model.optimizer.learning_rate.numpy())
    lr_used.append(lr)


lr_recorder = keras.callbacks.LambdaCallback(
    on_epoch_begin=record_lr
)

# compile() 配置怎样学习；fit() 才真正执行训练。
model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=initial_lr
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
history = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=10,
    batch_size=128,
    verbose=2,
    callbacks=[lr_callback, lr_recorder],
)

# fit() 返回 History；其中的字典按指标名保存每轮的值。
metrics = history.history
epochs = range(1, len(metrics["loss"]) + 1)

# 每次运行使用唯一目录，原始正式 results/checkpoints 保持不变。
runs_dir = experiment_dir / "runs"
runs_dir.mkdir(exist_ok=True)
run_dir = Path(tempfile.mkdtemp(prefix="train_linear_" if args.linear else "train_relu_", dir=runs_dir))
results_dir = run_dir / "results"
checkpoints_dir = run_dir / "checkpoints"
results_dir.mkdir()
checkpoints_dir.mkdir()
if args.linear:
    (run_dir / "baseline_history.csv").write_bytes(baseline_history_path.read_bytes())
print(f"本次独立运行目录：{run_dir}")

history_path = results_dir / f"training_history{suffix}.csv"
with history_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "epoch", "loss", "accuracy",
        "val_loss", "val_accuracy", "learning_rate"
    ])

    writer.writerows(
        zip(
            epochs,
            metrics["loss"],
            metrics["accuracy"],
            metrics["val_loss"],
            metrics["val_accuracy"],
            lr_used,
        )
    )

# 只保存图片，不打开绘图窗口。
plt.switch_backend("Agg")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, metric in zip(axes, ("loss", "accuracy")):
    for split, style, marker in [("Train", "-", "o"), ("Validation", "--", "s")]:
        key = metric if split == "Train" else f"val_{metric}"
        if args.linear:
            relu_values = [float(row[key]) for row in relu_history]
            ax.plot(relu_epochs, relu_values, color="tab:blue", linestyle=style,
                    marker=marker, label=f"A (ReLU) {split}")
        label = f"B (linear) {split}" if args.linear else split
        color = "tab:orange" if args.linear or split == "Validation" else "tab:blue"
        ax.plot(epochs, metrics[key], color=color, linestyle=style, marker=marker, label=label)
    ax.set(xlabel="Epoch", ylabel=metric.capitalize(), xticks=list(epochs))
    ax.grid(alpha=0.25)
    ax.legend()

curves_path = results_dir / ("relu_comparison.png" if args.linear else "training_curves.png")
fig.savefig(curves_path, dpi=150)
plt.close(fig)

# 保存第 10 轮结束时的完整模型，留到下一阶段做测试。
model_path = checkpoints_dir / f"mnist_mlp{suffix}.keras"
model.save(model_path)
print(f"训练历史：{history_path}")
print(f"训练曲线：{curves_path}")
print(f"本地模型：{model_path}")
