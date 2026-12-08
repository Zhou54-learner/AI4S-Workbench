# 论文入口与证据索引

建立：2026-12-04。本页是专题阅读入口，不是已完成的文献综述，也不是正式文献主索引。2026-12-08 已完成核心论文的一轮 AI 辅助讲解与证据讨论，实际理解及验收边界见 [学习日志](learning-log.md)。以下为阅读定位与候选资料；正式引用前仍需按选定版本复核图表和数值。

## 核心论文（已完成一轮辅助学习）

Vaswani, A. et al. (2017). **Attention Is All You Need.** Advances in Neural Information Processing Systems 30.

- [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- [NeurIPS 论文入口](https://papers.nips.cc/paper/7181-attention-is-all-you-need)
- 阅读定位：第 2 节背景；第 3 节模型架构（特别是 3.2 Attention）；第 4 节 Why Self-Attention；第 5 节训练；第 6 节结果；图 1、图 2 及表格中的复杂度、翻译结果和消融对照。实际引用前检查所选版本及编号。

## 2026-12-08 阅读定位补充

- [2017 NeurIPS 会议正式版 PDF](https://papers.nips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) 与 [arXiv v7](https://arxiv.org/abs/1706.03762v7)：区分不同版本，尤其英法翻译成绩与句法分析章节，不混用数据。此前对话讨论了版本差异；本次归档未重新核验原始 PDF。
- §3.1–3.5 / Figure 1–2：架构、注意力、FFN、嵌入、位置编码。§4 / Table 1：复杂度、串行步骤与路径；§5：训练设置；§6 / Table 2–3：机器翻译和模型变体；arXiv 扩展版 §6.3 / Table 4：句法分析；附录 Figure 3–5：真实 attention 可视化。正式使用时直接对照原图，自制权重示意不当作实测。

## 补充阅读（按需，不等于第二篇主讲）

- Rumelhart, Hinton & Williams (1986), [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0)：参数学习与内部表征的基础背景。
- Bahdanau, Cho & Bengio (2014 preprint / ICLR 2015), [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)：Transformer 之前的注意力机制与机器翻译背景。
- Brown et al. (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)：候选第二篇，重点是预训练、任务描述与上下文学习；具体历史意义与实验结论待精读。
- Kaplan et al. (2020), [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)：按需用于讨论规模化的经验规律与边界，不预设结论。

## 证据维护

正式讲解前核对原始论文中的任务、对照、指标、实验条件和结论；引用图表记录原图编号与链接，自制示意图明确标注简化或模拟。历史评价择要核对学术组织奖项说明及领域专家回顾，区分评价与自行判断。与 AI 辅助科学发现有关的案例另外核验原始声明、验证范围和当前状态；尚无核验材料，不在此预记其具体成果或正确性。

已有实验优先引用本工作台原记录，论文系统归档优先使用独立文献数据库；不下载或复制未经授权的第三方材料到公开仓库。
