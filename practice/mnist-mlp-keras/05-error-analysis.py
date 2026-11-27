"""AI 提供的练习骨架：人工样本，不是 MNIST 实测；核心 TODO 由学习者完成。"""

import numpy as np

y_true = np.array([0, 1, 2, 3, 4, 5])
pred_a = np.array([0, 1, 1, 3, 4, 0])
pred_b = np.array([0, 2, 2, 3, 0, 1])

print("真实标签:", y_true)
print("模型 A:", pred_a)
print("模型 B:", pred_b)

# TODO 1：分别生成 A、B 的错分布尔数组。
wrong_a = pred_a != y_true
wrong_b = pred_b != y_true
# TODO 2：找出两者均错、仅 A 错、仅 B 错、两者均对的样本。
wrong_ab = wrong_a & wrong_b
wrong_only_a = wrong_a & ~wrong_b
wrong_only_b = wrong_b & ~wrong_a
true_ab = ~wrong_a & ~wrong_b
# TODO 3：统计四种情况的数量，并检查总数是否等于样本数。
count_wrong_ab = np.sum(wrong_ab)
count_wrong_only_a = np.sum(wrong_only_a)
count_wrong_only_b = np.sum(wrong_only_b)
count_true_ab = np.sum(true_ab)
count_all = count_wrong_ab + count_wrong_only_a + count_wrong_only_b + count_true_ab
count_num = count_all == len(y_true)
print(
    f"AB均错误的样本数:{count_wrong_ab}",
    f"仅A错误的样本数:{count_wrong_only_a}",
    f"仅B错误的样本数:{count_wrong_only_b}",
    f"AB均正确的样本数:{count_true_ab}",
    f"样本总数:{count_all}",
    f"样本总数是否符合原样本数:{count_num}",
    sep="\n"
)
# TODO 4：输出各组样本索引（在学习完相应 API 后再做）。
indices_count_wrong_ab = np.flatnonzero(wrong_ab)
indices_count_wrong_only_a = np.flatnonzero(wrong_only_a)
indices_count_wrong_only_b = np.flatnonzero(wrong_only_b)
indices_count_true_ab = np.flatnonzero(true_ab)
print(
    indices_count_wrong_ab,
    indices_count_wrong_only_a,
    indices_count_wrong_only_b,
    indices_count_true_ab,
    sep="\n"
)