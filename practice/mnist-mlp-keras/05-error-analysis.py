"""AI 提供的练习骨架：人工样本，不是 MNIST 实测；核心 TODO 由学习者完成。"""

import numpy as np

y_true = np.array([0, 1, 2, 3, 4, 5])
pred_a = np.array([0, 1, 1, 3, 4, 0])
pred_b = np.array([0, 2, 2, 3, 0, 1])

print("真实标签:", y_true)
print("模型 A:", pred_a)
print("模型 B:", pred_b)

# TODO 1：分别生成 A、B 的错分布尔数组。
# TODO 2：找出两者均错、仅 A 错、仅 B 错、两者均对的样本。
# TODO 3：统计四种情况的数量，并检查总数是否等于样本数。
# TODO 4：输出各组样本索引（在学习完相应 API 后再做）。
