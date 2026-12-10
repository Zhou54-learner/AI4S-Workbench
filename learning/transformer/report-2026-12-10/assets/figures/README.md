# 全场图件资源库 v1（2026-12-10）

依据全部已确认学术设计及故事工作稿建立第一轮可编辑矢量素材。当前 **61学术主讲 + 2备查 + 25故事分镜 + 58尾声（含56个碎片）= 146张SVG**，另复用已有2版母图。原论文真实图件已核对页面，受下载环境限制未实际提取，独立索引与脚本不计入SVG数量。图件为视觉审查稿，不是正式PPT或最终审美定稿。

- [学术图预览册](preview-academic.md)
- [故事图预览册](preview-story.md)
- [推理母图](../inference.svg) · [训练母图](../training.svg)
- [原论文图件索引与提取脚本](original/README.md)
- [尾声完整图](finale/mosaic-full.svg) · [56片复位地图](finale/mosaic-map.svg) · [碎片及说明](finale/README.md)
- [核验记录](AUDIT.md)

## 学术上篇

同页多图按表内推荐顺序逐步呈现，特别P09、P12、P18、P26字母不等于演示顺序。P编号为设计组织单位，正式页数未锁定。保持量义和图例；图中文字与标题可按正式排版调整，但不改变确认叙事。

| 页面 | 内容 | 图件 | 类型 |
|---|---|---|---|
| P01 | 变长序列转换 | [P01a](academic/P01a.svg) | 机制/教学示意 |
| P02 | 递推结构及按需读取源信息 | [P02a](academic/P02a.svg) · [P02b](academic/P02b.svg) | 机制/教学示意 |
| P03 | Self-Attention与复杂度 | [P03a](academic/P03a.svg) · [P03b](academic/P03b.svg) | 机制/教学示意 |
| P04 | 限定源表征任务 | [P04a](academic/P04a.svg) | 机制/教学示意 |
| P05 | 状态依赖耦合 | [P05a](academic/P05a.svg) | 机制/教学示意 |
| P06 | 任务相关性 | [P06a](academic/P06a.svg) | 机制/教学示意 |
| P07 | Q、K、V分工 | [P07a](academic/P07a.svg) | 机制/教学示意 |
| P08 | Softmax与Scale | [P08a](academic/P08a.svg) · [P08b](academic/P08b.svg) | 机制/教学示意 |
| P09 | 单头矩阵计算 | [P09d](academic/P09d.svg) · [P09a](academic/P09a.svg) · [P09b](academic/P09b.svg) · [P09c](academic/P09c.svg) | 机制/教学示意 |
| P10 | 独立多头 | [P10a](academic/P10a.svg) · [P10b](academic/P10b.svg) | 机制/教学示意 |
| P11 | 多头结果融合 | [P11a](academic/P11a.svg) | 机制/教学示意 |
| P12 | 顺序与相位编码 | [P12a](academic/P12a.svg) · [P12d](academic/P12d.svg) · [P12b](academic/P12b.svg) | 机制/教学示意 |
| P13 | 内容和位置联合表征 | [P13a](academic/P13a.svg) · [P13b](academic/P13b.svg) | 机制/教学示意 |
| P14 | Residual与LayerNorm | [P14a](academic/P14a.svg) · [P14b](academic/P14b.svg) | 机制/教学示意 |
| P15 | 非线性加工与FFN | [P15a](academic/P15a.svg) · [P15b](academic/P15b.svg) | 机制/教学示意 |
| P16 | 完整Encoder层 | [P16a](academic/P16a.svg) | 机制/教学示意 |
| P17 | 逐token预测 | [P17a](academic/P17a.svg) | 机制/教学示意 |
| P18 | Cross-Attention | [P18a](academic/P18a.svg) · [P18b](academic/P18b.svg) · [P18e](academic/P18e.svg) · [P18c](academic/P18c.svg) · [P18d](academic/P18d.svg) | 机制/教学示意 |
| P19 | 词表输出 | [P19a](academic/P19a.svg) | 机制/教学示意 |
| P20 | 自回归推理 | [P20a](academic/P20a.svg) | 机制/教学示意 |
| P21 | 并行预测任务 | [P21a](academic/P21a.svg) | 机制/教学示意 |
| P22 | Causal Mask与右移 | [P22a](academic/P22a.svg) · [P22b](academic/P22b.svg) · [P22c](academic/P22c.svg) | 机制/教学示意 |
| P23 | 四种矩阵语义 | [P23a](academic/P23a.svg) · [P23b](academic/P23b.svg) | 机制/教学示意 |
| P24 | 完整Transformer | [P24a](academic/P24a.svg) | 复用母图及原文Fig1 |
| P25 | 损失与规则学习 | [P25a](academic/P25a.svg) · [P25b](academic/P25b.svg) | 机制/教学示意 |
| P26 | T0一次梯度更新 | [P26a](academic/P26a.svg) · [P26b](academic/P26b.svg) · [P26h](academic/P26h.svg) · [P26c](academic/P26c.svg) · [P26d](academic/P26d.svg) · [P26e](academic/P26e.svg) · [P26f](academic/P26f.svg) · [P26g](academic/P26g.svg) | T0实测 |
| P27 | 重新前向与Embedding联合学习 | [P27a](academic/P27a.svg) · [P27b](academic/P27b.svg) · [P27c](academic/P27c.svg) | 机制/教学示意 |
| P28 | 论文任务性能 | [P28a](academic/P28a.svg) | 原文表格数据重绘 |
| P29 | 多头消融 | [P29a](academic/P29a.svg) · [P29b](academic/P29b.svg) | 原文表格数据重绘 |
| P30 | 真实Attention阅读方式 | [P30a](academic/P30a.svg) | 另插原文Fig3–5 |
| P31 | 关联规律的学习 | [P31a](academic/P31a.svg) | 机制/教学示意 |

备查：[P12c多频率热图](backup/P12c.svg) · [P27d权重共享](backup/P27d.svg)；其余公式及推导沿用确认稿。

## 故事分镜

独立暖纸色矢量语言，抽象Token、彩色线索和丝线。场景编号对应故事稿；所有连线与粒子为概念示意，非真实模型权重或可守恒语义。最终美术风格待本人审定。

| 场景 | 叙事 | 素材 |
|---|---|---|
| P01 | 一个刚刚诞生的世界 | [S-P01](story/S-P01.svg) |
| P02 | 有人带来了许多故事 | [S-P02](story/S-P02.svg) |
| P03 | 一场不能偷看答案的练习 | [S-P03](story/S-P03.svg) |
| P04 | 第一次犯错 | [S-P04](story/S-P04.svg) |
| P05 | 一封沿来路返回的信 | [S-P05](story/S-P05.svg) |
| P06 | 一个故事，又一个故事 | [S-P06](story/S-P06.svg) |
| P07 | 今天，我叫bank | [S-P07](story/S-P07.svg) |
| E01 | 我是谁？ | [S-E01](story/S-E01.svg) |
| E02 | 从不同角度认识伙伴 | [S-E02](story/S-E02.svg) |
| E03 | 我没有丢掉原来的自己 | [S-E03](story/S-E03.svg) |
| E04 | 我先把自己整理一下 | [S-E04](story/S-E04.svg) |
| E05 | 我开始自己思考 | [S-E05](story/S-E05.svg) |
| E06 | 带着新的理解继续前进 | [S-E06](story/S-E06.svg) |
| E07 | 世界和我同时改变 | [S-E07](story/S-E07.svg) |
| E08 | 我们成为了彼此的一部分 | [S-E08](story/S-E08.svg) |
| D01 | 世界的另一端 | [S-D01](story/S-D01.svg) |
| D02 | 第一次询问 | [S-D02](story/S-D02.svg) |
| D03 | 我的信息跨越世界 | [S-D03](story/S-D03.svg) |
| D04 | 新世界也有自己的思考 | [S-D04](story/S-D04.svg) |
| D05 | 一次询问还不够 | [S-D05](story/S-D05.svg) |
| D06 | 第一个新成员诞生 | [S-D06](story/S-D06.svg) |
| D07 | 新成员回到世界 | [S-D07](story/S-D07.svg) |
| D08 | 只能听见过去的声音 | [S-D08](story/S-D08.svg) |
| D09 | 一起讲完故事 | [S-D09](story/S-D09.svg) |
| D10 | 原来不是我一个人的故事 | [S-D10](story/S-D10.svg) |

## 尾声

原创几何镶嵌画候选：授剑仪式，暗喻工具扩展人的探索能力。完整图及56片真实分区可复位；实际页数未锁定，暂不分配每页碎片。确认艺术风格后再排版。尾声引文仍按已有决策记录核验。

## 视觉与工程

学术图统一1200×675，蓝#3C5488输入、绿#00A087计算结果、红#E64B35参数与训练、橙#F39B7F固定辅助、青#4DBBD5辅助通道。矩阵行列、尺寸及元素含义见图内/图注，公式完整量义保留原确认稿；示意与真实数据明确区分。字体为等线、思源黑体等回退，故事使用宋体/思源宋体。SVG为源文件，可用Inkscape等编辑；PPT原生形状转换视Office版本。正式排版前须逐图投影检查、原图提取并核验，未经确认不改变文辞。


## 正式漫画版（2026-12-10）

《一个 Token 的旅程》C01–C12 的 12 张 WebP 原图已归档，6 张定稿，6 张选定原图待 PPT 局部修订。上方的故事分镜表列有全部 25 张历史 SVG。

[漫画原图与逐页验收](comics/README.md) · [原图 SHA-256 清单](comics/SHA256SUMS) · [PPT 局部修订交接说明](comics/CODEX-HANDOFF.md)
