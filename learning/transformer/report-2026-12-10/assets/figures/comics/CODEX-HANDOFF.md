# Codex 交接任务｜正式漫画原图归档及PPT局部修订

## A. 先完成原图归档

1. 定位本地 AI4S-Workbench 工作树，阅读 AGENTS.md 与现有 report-2026-12-10 目录规范，检查 git 状态，安全同步 main。不要覆盖其他未提交修改。
2. 解压本包到独立临时目录，按 SHA256SUMS 逐个核验 12 张 WebP（Windows 可使用 Python hashlib 或 PowerShell Get-FileHash）。任一不一致即停止并报告。
3. 将 C01.webp–C12.webp 原字节复制到 `learning/transformer/report-2026-12-10/assets/figures/comics/`。合并 README、manifest、SHA256SUMS 与本交接说明；保留已有历史记录及旧 SVG，更新陈旧的“待上传”状态仅在确认对应事实之后。不要重新编码或改写原图。README 中明确6张选定原图仍需局部修订。
4. 更新报告素材索引，限定变更范围。核验工作树图片哈希与清单完全一致，单独提交并推送（禁止强推）；从远程提交重新读取或独立拉取12张图片核验 SHA-256，报告实际提交 SHA 与校验结果。若权限、冲突或网络阻碍，报告而不是声称完成。

## B. PPT制作阶段的局部修正（仅在用户启动PPT制作时执行）

不要使用整图生成、滤镜、重压缩或覆盖原始 WebP。可在 PPT 中采用同色背景遮盖＋可编辑矢量图形/文字覆盖，或制作独立 SVG/PNG 衍生局部图；覆盖层与原图的对应关系需可检查。仅修改下述项目，其他内容和已确认讲解文辞禁止自由润色。C01/C03/C04/C06/C07/C12 不改图。各示意图均为教学示意，状态四维、两头各两维不是原版实际参数规模。

### C02（必须）
- 第2格下方，删除灰色未来 Token「上」指向 Correct target「河岸」的虚线箭头。未来目标位置不向当前预测传递信息；正确监督标签独立来自训练数据。
- 第3格下方，保留 top-1「银行」错误的说明，但重绘 Loss 的输入为预测概率分布与正确监督标签「河岸」两条独立路径。不要把 top-1 比较当作损失计算。只示例一个预测位置，多位置损失共同参与训练；不增加未经计算的数值。

### C05（必须）
- 第3、4格每个 Head 输出均为两分量，拼接成四分量，再经过输出投影得到四分量输出。删除第4格两个 Head 的具体数值，使用定性色块；保留 Attention Output [0.7, 0.4, -0.5, 0.2]，与C06衔接。禁止画成直接逐分量相加。第2格仅展示部分来源，权重不冒充测量值。
- 可选标题修正：Getting to Know My Partners from Different Angles（已经明确讨论过的唯一标题替换）。

### C08（必须）
- 重绘第2格六层堆叠示意。自下而上 Layer 1 至 Layer 6，每层恰好八个位置，每位置四分量。输入顺序 The / canoe / reached / the / bank / of / the / river，八列逐层对齐。分量颜色顺序蓝、紫、黄、粉，强度随层和位置变化，不用具体数值。层与层之间以整体状态传递箭头连接。无额外标点位置，不增加向量维度。其他分格保留。

### C09（必须）
- 第2格设备名 Self-Side Update 改为 Masked Self-Attention + Add & Norm；单个 BOS 仍发生状态变换。
- 第3格 bank、canoe、river 的所有 K 和 BOS 的 Q 都进入同一个 Matching 装置，再形成各自权重；将 river 的 K 从当前直接通往 Matching & Weights 的旁路改接至 Matching。V 不参与权重计算。仅展示部分有效源位置。
- 第4格权重作用于 V 并聚合，最右侧标签改为 Cross-Attention Output (for state update)。此处未展开 Add & Norm，避免将聚合结果等同于完整更新状态。源角色位置与源表征固定。

### C10（必须）
- 第3格重绘整个预测关系：Final state (after 6 layers) → Vocabulary projection → Logits (scores) → Softmax → Probabilities over the vocabulary → Next-token selection → 独木舟。分数不是概率；概率条只能出现在 Softmax 之后。使用简单定性示意，不引入具体数值。选择独立于 Softmax；无需规定唯一解码策略。
- 第2格补从 Layer 1 至 Layer 6 的逐层目标状态传递箭头，保留同一最终 Encoder 输出对各 Decoder 层的读取关系；每层内部具体机制不重复展开。六层是一次预测的深度，不是六次生成。
- 第1格作为 C09 同一层 Cross-Attention 的接续/回顾，不额外执行一次 Cross-Attention；如需标注，使用简洁的 recap/continuation 说明。源侧与目标侧状态不可混同。

### C11
- 必须：第2格 Head 1/Head 2 的输出均改为两分量，与C05示意规模一致；两个 Head 都能读取 BOS / 独木舟 / 到达（当前末位置）。
- 建议：第3格增加矩阵行列含义：Rows: receiving positions; Columns: information sources。矩阵保持三行三列，行从 BOS、独木舟、到达，列同序；允许区域为下三角含对角线。不约束对完整有效源信息的读取。
- 建议：第4格两次预测分别高亮当前末位置「到达」与「了」。前缀 BOS / 独木舟 / 到达 → 了；BOS / 独木舟 / 到达 / 了 → 河岸。新生成 Token 不进入本轮输入。

## C. 验收要求

- 逐张核查原图哈希；PPT中所有6张待修图均落实必须项，并保留原图。
- 所有科学连线、层数、位置数、特征维度、英文及中文标签准确。教学示例与实测明确区分。
- 导出或渲染实际PPT页面，逐页检查覆盖区域是否遮挡关键信息、字体是否清晰、是否存在残留错误箭头或数值。记录必改项验收与建议项是否执行。
- 不得自行改变已定稿文字、报告叙事、其他图件或仓库架构。若当前工具不能准确进行覆盖修订，明确报告具体待修项，不得以未经核验的示意替代。
- 汇报仓库提交、原图校验结果、PPT修订进度与未完成事项。原图归档与PPT制作分开报告；原图提交成功不等于PPT修正完成。
