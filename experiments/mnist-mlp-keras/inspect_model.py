import keras
from keras import layers

model = keras.Sequential([
	keras.Input(shape=(28, 28)),
	layers.Flatten(),
	layers.Dense(128, activation="relu"),
	layers.Dense(64, activation="relu"),
	layers.Dense(10, activation="softmax")
])

model.summary()

# 取训练集的第一张图片，不使用测试集。
(x_train, y_train), _ = keras.datasets.mnist.load_data()
image = x_train[0].astype("float32") / 255.0
image_batch = image[None, :, :]  # 在最前面增加批次维度。

probabilities = model(image_batch, training=False).numpy()

print(f"\n真实标签：{y_train[0]}")
print(f"输入：{image_batch.shape}，{image_batch.dtype}，像素范围 [{image_batch.min():.1f}, {image_batch.max():.1f}]")
print(f"未训练模型的输出形状：{probabilities.shape}")
for digit, probability in enumerate(probabilities[0]):
    print(f"  {digit}: {probability:.8f}")
print(f"概率总和：{probabilities[0].sum():.8f}")
