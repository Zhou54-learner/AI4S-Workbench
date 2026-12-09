# Transformer 学术汇报｜完整设计初稿 v1.0

2026-12-09 本人确认整体节奏与训练序曲；Human + AI Collaboration。此处为当前设计基线，不是逐页定稿、正式讲稿、实际演示或研究成果。主讲唯一核心论文 Attention Is All You Need (2017)，面向物理/数学背景、AI 基础不一的学术听众。实际时长、页数未审定；旧 30 分钟是假设，不锁定。

## 阅读与接续

- [学术线及完整演说顺序](academic-outline.md)：原文问题驱动、物理抽象、机制、推理、训练、证据。
- [一个 Token 的旅程](token-journey.md)：序曲、Encoder 第一幕、Decoder 第二幕、全景终幕及回切；保存接近演说的工作稿和逐场景机制，不是最终润色稿。
- [视觉体系与信息流母图](visual-design.md)：两版展平结构、四种尺度、独立故事插画、时间演化、正式图件计划及科学审查。
- [推理母图 SVG](assets/inference.svg) · [训练母图 SVG](assets/training.svg)：按对话认可的结构重建的可编辑静态归档图，非原聊天交互组件的逐像素复制；未正式适配投影。
- [决策记录、证据与下一轮设计](decisions-and-next.md)：确认项、历史演化、资料、边界、逐节优化入口。
- [旧版历史构思](../report-design.md) · [学习日志](../learning-log.md) · [数学追踪](../attention-mechanism.md) · [论文来源](../references.md) · [实验入口](../../../experiments/transformer/OVERVIEW.md)。

- [01 研究动机基础解释储备](01-motivation-notes.md)：Table 1 全部复杂度推导与基本问答。

## 一句话说明当前方案

先用原论文的科学问题、数学构造和系统信息流讲完整台机器，再以独立图文故事《一个 Token 的旅程》重新经历训练和推理，最后返回学术母图，收束为对信息关联、科学探索与人的主体性的思考。

当前接续点：01 研究动机已提出主讲草案并补充 Table 1 基础解释储备，待本人审查后继续逐部分设计，暂不自动进入 PPT 制作、不新训模型、不重写已认可故事结构。故事主要待语言润色、画面设计、分镜和节奏优化。
