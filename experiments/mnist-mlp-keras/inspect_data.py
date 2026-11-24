import keras
import matplotlib.pyplot as plt

# Keras 返回两组（图片，标签）；第一次运行时会下载 MNIST。
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

for name, images, labels in [("训练集", x_train, y_train), ("测试集", x_test, y_test)]:
    print(f"{name}：{len(images)} 张图片")
    print(f"  图片形状：{images.shape}，类型：{images.dtype}")
    print(f"  标签形状：{labels.shape}，类型：{labels.dtype}")
    print(f"  原始像素范围：[{images.min()}, {images.max()}]")

    # 转为浮点数后除以 255，保留原始图片不变。
    normalized = images.astype("float32")
    normalized /= 255.0
    print(f"  归一化像素范围：[{normalized.min()}, {normalized.max()}]，类型：{normalized.dtype}\n")

image = x_train[0]
flat_image = image.reshape(-1)
assert image.shape == (28, 28) and flat_image.shape == (784,)
print(f"单张图片形状：{image.shape} → {flat_image.shape}（{flat_image.size} 个像素）")
print("形状说明：图片的三个维度是（张数、高、宽），每张图对应一个标签。")
print("归一化只改变像素的数值和类型；展平把一张图的行和列合为一维，像素总数不变。")

fig, axes = plt.subplots(3, 3, figsize=(6, 6), layout="constrained")
fig.suptitle("MNIST: first 9 training images")
for i, ax in enumerate(axes.flat):
    ax.imshow(x_train[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(f"Label: {y_train[i]}")
    ax.set_axis_off()
plt.show()
