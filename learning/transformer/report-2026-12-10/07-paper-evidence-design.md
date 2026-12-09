# 07 原论文证据｜确认版（2026-12-10）

本人确认此前已讨论定稿，现补齐归档。P28–31约5–7分钟，作为学术上篇闭环。会议版 Table 2/3 与 arXiv v7 Figure 3–5 分别标来源；不得混用英法版本成绩。主讲不变成结果综述。图表及完整备查保留。

## P28 Does the Architecture Work?
WMT14 EN-DE newstest2014，NeurIPS2017 Table 2（p8）。重绘双横条图，零起点，灰=此前模型、绿=Transformer。数据（BLEU，训练估算 FLOPs/10^18）：GNMT+RL 24.60,23；ConvS2S 25.16,9.6；MoE 26.03,20；ConvS2S Ensemble 26.36,77；Base 27.3,3.3；Big 28.4,23。Base 8 P100约12h；Big同样8张约3.5天。EN-FR Big会议版41.0，当时领先单模型，非超过所有ensemble；arXiv v7摘要/Table2为41.8，不混用。原文成本估算非同硬件严格对照。BLEU不是正确率。回收任务、并行设计与计算成本。
## P29 Why Multiple Attention Heads?
Table3(A)+Base，EN-DE newstest2013开发集（非上页测试集）。h,d_k=d_v,PPL,BLEU：1,512,5.29,24.9；4,128,5.00,25.5；8,64,4.92,25.8；16,32,4.91,25.8；32,16,5.01,25.4。h*d_k=h*d_v=d_model=512。h头数，d_k匹配宽度，d_v内容宽度，d_model状态宽度；固定主要矩阵乘法规模，非严格相同耗时。单头较弱，适中头数更好，过多头下降；头数和单头宽度共同变化，不能单独隔离，不能断言8头唯一最优。结构对照：每个头读取完整输入，框宽代表投影宽度；开发集BLEU等间距配置图、标数值及截断纵轴，PPL备查或同页小表。
## P30 What Did the Model Learn to Attend To?
先把A^r_ij矩阵行转换为连线，r头号，i接收位置，j来源位置，元素为归一化聚合权重；教学矩阵/连线数值非实测。实际原图颜色代表不同head，线条强度对应权重。
Figure3（arXiv v7 p13）：Encoder第5层（共6层），making与more/difficult跨距离关系；只观察making。Figure4（p14）：完整head5，上图；下图its单行的heads5/6，与Law、application关联；语言结构可能解释，非因果证明。Figure5（p15）：同层同句不同head的关系模式。原图依次呈现，优先真实原图，不模拟真实权重；辅助示意标清非原图。A^r=softmax_row((XW_Q^r)(XW_K^r)^T/√d_k)，X当前状态，W_Q/K^r为独立学习规则，d_k匹配维，A^r为当前输入产生的权重。高权重不等于最终预测因果贡献，V和后续层也参与。
## P31 The Emergence of Learned Relationships
概念画面：灰线为候选交互通道，绿线为某输入学习后较强关系，节点为信息状态，非真实训练轨迹，不暗示初始均匀、学习后稀疏或固定权重。回归02物理模型与06联合学习；任务监督→参数学习→依输入产生的关系。核心句：我们设计了信息相互作用的数学形式，却让具体的信息相互作用规律在训练中逐渐形成。过渡：此前在机器外部，接下来进入一个信息单元的视角，经历《一个Token的旅程》。

## 基础解释储备
B1 BLEU=100 BP exp(Σ_n w_n ln p_n)，n为n-gram阶数，p_n修正精确率，w_n权重，BP短句惩罚；非准确率，不能穷尽语义质量。B2 C≈T_train*N_GPU*R_GPU，时间秒、GPU数、估计持续FLOPs/s。Base 12*3600*8*9.5e12=3.2832e18。B3 h n² d_k=n²d，h n² d_v=n²d；主要乘法，softmax与存储仍随头数。B4 PPL=exp(−Σ_i ln p_i/T)，T有效位置，p_i正确子词概率，越低平均负对数似然越小，不跨分词比较。B5 Table3B减小Key宽度表现下降；C深宽影响性能非单调；D dropout/label smoothing影响泛化；E learned PE与sinusoid接近；arXiv Table4句法分析为重训非零样本。B6 h_i^r=Σ_j a_ij^r v_j^r，权重、内容、聚合，关联模式非因果机制证据。
来源：Vaswani et al., Attention Is All You Need, NeurIPS 2017 https://papers.nips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf （Figure1/2 p3/4、Table2/3 p8/9）；arXiv:1706.03762v7 https://arxiv.org/pdf/1706.03762v7 （Figure3–5 p13–15）。本轮重新截图核对会议版图1/2与表2/3、v7图3/4；图5初次重取遇验证码，改用无版本号的 arXiv PDF，首页确认仍为 v7，已截图核对p15；原始文件提取仍待执行。不新增实验。
