# MNIST MLP：自主代码实践

**当前任务：布尔数组与错分统计。** 正式 MNIST 实验已完成训练、ReLU 对照和独立测试；学习进度不要求与实验开发同步。

参考基准：正式项目 [experiments/mnist-mlp-keras](../../experiments/mnist-mlp-keras/README.md)，代码版本 [0211302](https://github.com/Zhou54-learner/AI4S-Workbench/tree/0211302c4c8534be44454a3a770c28ca5dd36a45/experiments/mnist-mlp-keras)。此版本对应正式独立测试阶段；此后的输出保护改动不改变这里的学习基准。理论记录见[神经网络基础](../../learning/foundations/neural-network-basics.md)。

| 学习内容 | 对应参考文件 | 当前状态 |
| --- | --- | --- |
| 随机索引、数据划分、归一化 | train.py | 对话中独立模拟正确；索引和数据的区别已补充 |
| 条件表达式、布尔变量、f-string | train.py | 对话中修正赋值/比较混淆，完成文件名练习 |
| History、字典、range、列表索引 | train.py | 对话中修正循环冒号、键与索引偏移 |
| 概率数组、axis、max/argmax | evaluate.py | 对话中结果正确；已纠正行列方向表述 |
| 布尔数组、错误样本交集 | evaluate.py | 待完成：[05-error-analysis.py](05-error-analysis.py) |
| 混淆矩阵 | evaluate.py | 待学习 |
| 线性层等效折叠 | train.py 的线性模型 | 待独立推导及数值验证 |

前四项是既有聊天练习的真实进度，不代表本地已运行，也不补造历史代码提交。后续可按需要亲手复现并提交。

## 当前练习

打开 `05-error-analysis.py`，先运行现有示例观察输入，再按 TODO 完成核心代码。样本是 AI 提供的人工示例，与正式 MNIST 测试集无关。可使用断点观察布尔数组和索引。完成后保存自己的代码；Codex 只给提示和检查，不能代填核心答案。

学习版本与项目版本的对应关系由本 README 维护；升级参考时记录新 commit、影响及是否需要重做练习。不覆盖已有的个人实现。
