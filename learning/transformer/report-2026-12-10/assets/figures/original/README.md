# 原论文图件索引（原始文件待提取）

原论文图不是示意重绘，必须在 PPT 采用作者真实图像。已核对来源页面，当前执行环境无法下载 PDF 文件，因此这里保存明确的版本、页码、裁切方案及自动提取脚本，不声称已获得 PNG/PDF 原图。不要以 P30a 教学权重取代 Figure 3–5。

| 计划使用 | 原图编号 | 版本 / PDF页码（1起计） | 说明 |
|---|---|---|---|
| P09 / P11 | Figure 2 | NeurIPS 2017，4 | scaled dot-product 与 multi-head 架构对照 |
| P24 | Figure 1 | NeurIPS 2017，3 | 原始完整结构，右移与Mask |
| P03 | Table 1 | NeurIPS 2017，6 | 结构复杂度及路径，另有P03b重绘 |
| P28 | Table 2 | NeurIPS 2017，8 | WMT14质量及估算训练成本，P28a重绘 |
| P29 | Table 3 | NeurIPS 2017，9 | 消融，P29a重绘 |
| P30 | Figure 3 | arXiv v7，13 | making…more difficult，第5/6层（即第5层，共6层） |
| P30 | Figure 4 | arXiv v7，14 | 上：Head5；下：its 的Head5/6 |
| P30 | Figure 5 | arXiv v7，15 | 第5层不同Head模式 |

- [NeurIPS 2017正式会议版](https://papers.nips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)
- [arXiv:1706.03762v7](https://arxiv.org/pdf/1706.03762v7)（[备选原文链接](https://arxiv.org/pdf/1706.03762)，先核对首页为v7）
- 图注统一写 Vaswani et al., *Attention Is All You Need*, NeurIPS 2017, Figure n / Table n；附录另标 arXiv:1706.03762v7 (2023), Fig. n。原文 v7 首页允许在适当署名的学术作品中复用论文图表。
- 不混用英法结果的两个版本。重绘只使用表内实际数据，附录图只使用原始图。原图保留作者颜色，不能擅自重着色。

## 本地提取

在可以联网的工作站运行：
```bash
python -m pip install pymupdf
python extract_original_figures.py
```
也可先下载两份 PDF 到本目录，命名为 `neurips2017.pdf`、`arxiv-v7.pdf`。脚本按页内归一化裁切区域生成 300dpi PNG 和单页裁切 PDF，完整图注保留；每张同时保存整页供核查。第一次执行后必须逐张检查裁边及版本，再插入 PPT。当前未成功实际运行下载/裁切，不把索引和脚本算成已完成原图。
