import csv
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers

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

model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])

# compile() 配置怎样学习；fit() 才真正执行训练。
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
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
)

# fit() 返回 History；其中的字典按指标名保存每轮的值。
metrics = history.history
epochs = range(1, len(metrics["loss"]) + 1)

experiment_dir = Path(__file__).resolve().parent
results_dir = experiment_dir / "results"
checkpoints_dir = experiment_dir / "checkpoints"
results_dir.mkdir(exist_ok=True)
checkpoints_dir.mkdir(exist_ok=True)

history_path = results_dir / "training_history.csv"
with history_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["epoch", "loss", "accuracy", "val_loss", "val_accuracy"])
    writer.writerows(
        zip(epochs, metrics["loss"], metrics["accuracy"],
            metrics["val_loss"], metrics["val_accuracy"])
    )

# 只保存图片，不打开绘图窗口。
plt.switch_backend("Agg")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, metric in zip(axes, ("loss", "accuracy")):
    ax.plot(epochs, metrics[metric], marker="o", label="Train")
    ax.plot(epochs, metrics[f"val_{metric}"], marker="s", linestyle="--", label="Validation")
    ax.set(xlabel="Epoch", ylabel=metric.capitalize(), xticks=list(epochs))
    ax.grid(alpha=0.25)
    ax.legend()

curves_path = results_dir / "training_curves.png"
fig.savefig(curves_path, dpi=150)
plt.close(fig)

# 保存第 10 轮结束时的完整模型，留到下一阶段做测试。
model_path = checkpoints_dir / "mnist_mlp.keras"
model.save(model_path)
print(f"训练历史：{history_path}")
print(f"训练曲线：{curves_path}")
print(f"本地模型：{model_path}")
