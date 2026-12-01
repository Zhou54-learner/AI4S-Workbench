# E01 · 自主实验原始证据（2026-12-01）

这七次运行由学习者在 `practice/mnist-mlp-keras` 自主调参与运行。Codex 只读核验并归档，不重跑个人脚本，不把 Track B 的结果补入 Track A。下表时间取自各 `.keras` 的 `metadata.json`（本地保存时间，UTC+08:00；**不是训练耗时**）；CSV 文件修改时间另以 UTC 保存在[机器可读索引](run-index.csv)。指标为第 10 轮验证值。

| 策略 | 原目录（相对于模块的 `runs/`）与逐轮原件 | 保存时间 | 验证 Loss | 验证 Accuracy |
|---|---|---:|---:|---:|
| F1 固定 0.00001 | [train_relu_nu3_wh7m](train_relu_nu3_wh7m/training_history.csv) | 21:29:26 | 0.428082 | 89.400% |
| F2 固定 0.0001 | [train_relu__nhxr6u3](train_relu__nhxr6u3/training_history.csv) | 21:51:37 | 0.157363 | 95.650% |
| F3 固定 0.001 | [train_relu_8dw3u639](train_relu_8dw3u639/training_history.csv) | 18:54:18 | 0.111481 | 97.050% |
| F4 固定 0.01 | [train_relu_2evm8bdf](train_relu_2evm8bdf/training_history.csv) | 21:49:33 | 0.145311 | 96.917% |
| F5 固定 0.1 | [train_relu_blveq1fc](train_relu_blveq1fc/training_history.csv) | 21:43:11 | 1.057683 | 56.500% |
| S01 分段 | [train_relu_faqokmhl](train_relu_faqokmhl/training_history.csv) | 22:14:09 | 0.101482 | 97.600% |
| S02 平台降率 | [train_relu_m7z3b_yh](train_relu_m7z3b_yh/training_history.csv) | 22:23:27 | 0.083273 | 97.700% |

**如何认定对应关系。** 七个 CSV 都是 1–10 轮，每个都有同目录的曲线及最终模型。五个无 LR 列的记录与学习者报告的固定组一一对应：逐个读取原模型 `config.json → compile_config.optimizer.config.learning_rate`，再与 `model.weights.h5 → optimizer/vars/1` 交叉核验，五个终值各不相同；所有 `optimizer/vars/0` 都为 4,220。固定脚本没有调度器；其留存版本只有最后编辑值 0.0001，不能当作五个历史脚本快照，也不将最终优化器快照冒充逐轮 LR 实测。F3 原 CSV 与此前正式基线 CSV 逐字节相同，但这里归档的是本次自主目录中的文件。没有根据表现或时间先后猜测 LR。

S01、S02 的目录由本人指认，并由逐轮 CSV 及最终 Adam 值复核：S01 实际使用 0.01 × 3、0.001 × 7；S02 实际使用约 0.01 × 5、0.001 × 4、0.0001 × 1（首次用新值在第 6、10 轮）。浮点原值保留在 CSV 中。七组均无逐轮耗时记录，原始文件也不能证明每一轮的批次顺序或初始权重哈希；这些项目不做双轨数值比较。

**保全范围。** 各目录中的 `training_history.csv`、`training_curves.png` 为 `runs/<原目录>/results/` 的逐字节副本；三个脚本在模块原位置原样入库（不重写换行）。[SHA-256 清单](SHA256SUMS.txt) 的路径相对于 `practice/mnist-mlp-keras/`，覆盖 3 个脚本、7 个 CSV、7 张图。原模型仍在本机 `runs/<原目录>/checkpoints/mnist_mlp.keras`，只在索引中保存哈希、优化器实测元数据，不提交权重。曲线仅含训练指标，PNG 元数据仅有 Matplotlib 版本和 DPI；没有归档数据集、机器路径或凭据。此索引、表和说明是 AI 事后整理，不是原始日志。

**本机完整备份（不随 Git 分发）。** 本目录另有 `E01-originals.local.zip`：保留模块原相对路径的 3 个脚本，加上七个原运行目录的 CSV、PNG 和 `.keras`，共 **24 个成员**。创建后已逐个解压读取并与源 SHA-256 核对（24/24）；ZIP 本身的[校验值](LOCAL-ZIP-SHA256.txt)入库，ZIP 由本目录专用忽略规则排除。这是同一磁盘的第二份副本，不替代异地备份；新克隆不会自带模型或 ZIP。
