import argparse
import json
import tempfile
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np


def evaluate_model(model, x_test, y_test):
    # 单个模型：返回整批指标、逐图概率和逐图预测类别。
    metrics = model.evaluate(x_test, y_test, return_dict=True)       # 包含 loss 和 accuracy 的字典
    probabilities = model.predict(x_test)          # 每张图的十类概率，形状 (10000, 10)
    predicted_labels = np.argmax(probabilities, axis=1)             # 每张图的预测类别，形状 (10000,)
    return metrics, probabilities, predicted_labels


def plot_confusion_matrices(matrices, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    max_count = max(matrix.max() for matrix in matrices.values())
    for ax, (name, matrix) in zip(axes, matrices.items()):
        heatmap = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max_count)
        ax.set(title=f"Model {name}", xlabel="Predicted label", ylabel="True label",
               xticks=range(10), yticks=range(10))
        for true_label in range(10):
            for predicted_label in range(10):
                count = matrix[true_label, predicted_label]
                color = "white" if count > max_count / 2 else "black"
                ax.text(predicted_label, true_label, str(count), ha="center",
                        va="center", color=color, fontsize=8)
    fig.colorbar(heatmap, ax=axes, shrink=0.82, label="Images")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_examples(images, labels, predictions, probabilities, groups, path):
    # 先按错分组合分组，再固定种子抽样；每组最多两张。
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(3, 2, figsize=(7.5, 9), layout="constrained")
    example_indices = {}
    for row, (name, mask) in zip(axes, groups.items()):
        candidates = np.flatnonzero(mask)
        indices = np.sort(rng.choice(candidates, size=min(2, len(candidates)), replace=False))
        example_indices[name] = indices.tolist()
        for ax in row:
            ax.set_axis_off()
        if len(indices) == 0:
            row[0].set_title(f"{name} | No examples")
        for ax, i in zip(row, indices):
            label_a, label_b = predictions["A"][i], predictions["B"][i]
            prob_a = probabilities["A"][i, label_a]
            prob_b = probabilities["B"][i, label_b]
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(f"{name} | Test #{i} | True: {labels[i]}\n"
                         f"A: {label_a} ({prob_a:.1%}) | B: {label_b} ({prob_b:.1%})",
                         fontsize=10)
    fig.supxlabel("MNIST test images: Yann LeCun and Corinna Cortes | CC BY-SA 3.0", fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return example_indices


def main():
    experiment_dir = Path(__file__).resolve().parent
    checkpoints = experiment_dir / "checkpoints"
    parser = argparse.ArgumentParser(description="Reproduce the MNIST test evaluation without overwriting archived results.")
    parser.add_argument("--model-a", type=Path, default=checkpoints / "mnist_mlp.keras")
    parser.add_argument("--model-b", type=Path, default=checkpoints / "mnist_mlp_linear.keras")
    args = parser.parse_args()
    model_paths = {"A": args.model_a.resolve(), "B": args.model_b.resolve()}
    for name, path in model_paths.items():
        if not path.is_file():
            parser.error(f"Model {name} not found: {path}")
        print(f"模型 {name}（只读）：{path}")
    _, (x_test_raw, y_test) = keras.datasets.mnist.load_data()
    x_test = x_test_raw.astype("float32") / 255.0

    predictions, probabilities, matrices = {}, {}, {}
    report = {
        "test_images": len(y_test),
        "models": {},
        "model_sources": {name: str(path) for name, path in model_paths.items()},
    }
    for name, path in model_paths.items():
        model = keras.models.load_model(path)
        metrics, probs, labels = evaluate_model(model, x_test, y_test)
        print(f"模型 {name}：十类概率形状 {probs.shape}，预测类别形状 {labels.shape}")
        probabilities[name] = probs
        predictions[name] = labels

        # 矩阵的行是真实类别，列是预测类别；每张图给对应格子加 1。
        matrix = np.zeros((10, 10), dtype=int)
        np.add.at(matrix, (y_test, labels), 1)
        matrices[name] = matrix
        report["models"][name] = {
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "wrong": len(y_test) - int(np.trace(matrix)),
            "confusion_matrix": matrix.tolist(),
        }
        print(f"模型 {name}：测试 Loss={metrics['loss']:.4f}，Accuracy={metrics['accuracy']:.2%}")

    wrong_a = predictions["A"] != y_test
    wrong_b = predictions["B"] != y_test
    groups = {
        "Both wrong": wrong_a & wrong_b,
        "Only A wrong": wrong_a & ~wrong_b,
        "Only B wrong": ~wrong_a & wrong_b,
    }
    report["error_overlap"] = {name: int(mask.sum()) for name, mask in groups.items()}
    print("错分数量：", report["error_overlap"])

    plt.switch_backend("Agg")
    # 重复评价只写入独立运行目录，不改写正式测试结果。
    runs_dir = experiment_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="evaluate_", dir=runs_dir))
    results = run_dir / "results"
    results.mkdir()
    print(f"本次独立评价目录：{results}")
    plot_confusion_matrices(matrices, results / "test_confusion_matrices.png")
    report["error_example_indices"] = plot_error_examples(
        x_test_raw, y_test, predictions, probabilities, groups, results / "test_error_examples.png"
    )
    (results / "test_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
