"""Full precision tables and the reader-facing numerical audit (rounded for display only)."""
from collections import defaultdict

from evidence import BS, FLOOR, SESSION, csv_out, json_out


def calculate(d):
    final={r['label']:r for r in d['finals']}; pairs=[];spreads=[];changes=[]
    for b in BS:
        f,s=(final[f'E02-03A/{m}-B{b}'] for m in ['fixed','scaled'])
        pairs.append(dict(batch_size=b,fixed_source=f['source_case'],scaled_source=s['source_case'],same_source=f['case_directory']==s['case_directory'],
                     fixed_lr=f['learning_rate'],scaled_lr=s['learning_rate'],fixed_accuracy=f['val_accuracy'],scaled_accuracy=s['val_accuracy'],
                     accuracy_delta_pp=100*(s['val_accuracy']-f['val_accuracy']),fixed_loss=f['val_loss'],scaled_loss=s['val_loss'],loss_delta=s['val_loss']-f['val_loss']))
    for mode in ('fixed','scaled'):
        for k,mult,unit in [('accuracy',100,'percentage_points'),('loss',1,'loss')]:
            v=mode+'_'+k;lo=min(pairs,key=lambda p:p[v]);hi=max(pairs,key=lambda p:p[v])
            spreads.append(dict(policy=mode,metric='final_val_'+k,min_batch=lo['batch_size'],max_batch=hi['batch_size'],
                minimum=lo[v],maximum=hi[v],range_native=hi[v]-lo[v],range_display_units=(hi[v]-lo[v])*mult,range_unit=unit))
    for src,dst in [('E02-03B/S02','E02-03B/S03'),('E03-01/W256','E03-01/W512')]:
        for k in ('parameters','step','train_seconds','val_accuracy','val_loss','best_val_loss','loss'):
            a,b=final[src][k],final[dst][k]
            changes.append(dict(reference=src,comparison=dst,metric=k,reference_value=a,comparison_value=b,
                       change=b-a,change_pct_of_reference=100*(b-a)/a,
                       accuracy_change_pp=100*(b-a) if k=='val_accuracy' else '',
                       net_correct_change_of_6000=round((b-a)*6000) if k=='val_accuracy' else ''))
    for r in pairs:
        if r['batch_size']==128: assert r['same_source'] and r['accuracy_delta_pp']==r['loss_delta']==0
    layerstats=[]; each=defaultdict(list)
    for r in d['diagnostics']:each[r['case_directory'],r['layer']].append(r)
    for (_,layer),series in each.items():
        s=series[0];rec={k:s[k] for k in ('architecture_label','e03_labels','source_case','protocol_sha256','case_directory','architecture','layer','width','raw_csv')}
        rec['observed_nodes']=len(series)
        for k in ('gradient_rms','kernel_rms','bias_rms','relu_zero_fraction'):
            for name,op in [('min',min),('max',max)]:
                at=op(series,key=lambda r:r[k]);rec[f'{k}_{name}']=at[k];rec[f'{k}_{name}_epoch']=at['epoch']
            for epoch in [1,5,10]:rec[f'{k}_e{epoch}']=series[epoch-1][k]
        layerstats.append(rec)
    return dict(pairs=pairs,spreads=spreads,changes=changes,layerstats=layerstats,final=final)


def write_tables(out,d,v,fit,gn):
    dest=out/'tables'; dest.mkdir()
    tables={'label_sources':d['mappings'],'history_unique':d['histories'],'validation_nodes_49':d['finals'],
            'linear_pairs':v['pairs'],'linear_ranges':v['spreads'],'contrasts':v['changes'],
            'fixed192': [r for r in d['finals'] if r['label'].startswith('E03-03/')],
            'diagnostics_layers':d['diagnostics'],'diagnostics_layer_summary':v['layerstats'],'diagnostics_ratios':d['ratios'],
            'gn01_rmse':gn}
    for name,records in tables.items():csv_out(dest/(name+'.csv'),records)
    json_out(dest/'gn01_fit.json',fit)
    return tables


def write_report(out,d,v,fit):
    fi=v['final']; diag=d['diagnostics']; rat=d['ratios'];unique=[r for r in d['finals'] if r['action']=='trained'];great=max(unique,key=lambda r:r['final_minus_best_loss']); nlast=sum(r['best_node']==10 for r in unique)
    lines=['# E02/E03 Track A ｜ 数值复核报告', '',
        '来源：本人已完成的 MNIST 正式运行，训练种子 42。此次只读二次处理；没有训练、加载模型推理、抽取新探针、访问测试集或开展 Track B。数值为单次训练与单机计时的描述，不给出显著性或因果判断。', '',
        '## 样本、标签与复用', '',
        f'- 已校验会话 `{SESSION.name}`：49 个标签、37 次实际训练、12 个复用标签。每个唯一训练有 10 个验证节点，共 370 条。来自 17 次训练的分层诊断有 {len(diag)} 条，覆盖 58 个“结构 × 隐藏层”。全部 18 个 E03 标签可映射到这些记录。',
        '- 逐组核对了请求配置、执行协议、实际训练批次与学习率、更新步数、处理样本数、模型参数数目、源码版本、单组完整性封签、选择清单和原 comparison 表。49 个标签的最终及最佳节点逐项回查 history 与 result；54,000 / 6,000 的原始行号顺序与 E01 SHA-256 一致。',
        '- 复用例：B=128 共同基线同时用于两个预算、两种 LR 对照、S01 与固定 192 组额外对照；W128 与 D2 同源。复用值不是独立重复观测。见 [逐标签来源](tables/label_sources.csv)。',
        '- 耗时为 `train_seconds`：含洗牌、取批、更新、同步及首次追踪；不含验证、诊断、建模与文件操作。比较表另保留验证与诊断耗时。准确率差用百分点（pp），不把它当作相对百分变化。', '',
        '## 1 · 固定轮数与固定更新数', '',
        '| B | 10 轮：实际步数 | 4,220 步：处理样本数 | 10 轮：最终 Acc / Loss | 4,220 步：最终 Acc / Loss |','|---:|---:|---:|---:|---:|']
    for b in BS:
        a,r=(fi[f'{f}/B{b}'] for f in ('E02-01','E02-02'))
        lines.append(f"| {b} | {a['step']:,} | {r['processed_samples']:,} | {a['val_accuracy']:.3%} / {a['val_loss']:.6f} | {r['val_accuracy']:.3%} / {r['val_loss']:.6f} |")
    lines += ['', '固定 10 轮每组均处理 540,000 张次。固定 4,220 步各组的暴露量不同：上表使用实测累计值，含末批。图册直接叠加两种预算的同一指标，未将一组的验证节点插值到另一组。','','## 2 · Linear Scaling 的配对差与组间极差','',
            '| 策略 | 指标 | 最小值（B） | 最大值（B） | 极差 |','|---|---|---:|---:|---:|']
    for r in v['spreads']:
        acc=r['metric'].endswith('accuracy');fmt='.3%' if acc else '.6f';spread=f"{r['range_display_units']:.4f} pp" if acc else f"{r['range_native']:.8f}"
        lines.append(f"| {r['policy']} | {r['metric']} | {r['minimum']:{fmt}} ({r['min_batch']}) | {r['maximum']:{fmt}} ({r['max_batch']}) | {spread} |")
    lines+=['','极差 = 七组最终值的最大值减最小值，不是训练种子间方差。下面先在同一 B 内相减，方向固定为 **scaled − fixed**。','','| B | LR：固定 → 缩放 | Δ Acc（pp） | Δ Loss |','|---:|---:|---:|---:|']
    for r in v['pairs']:lines.append(f"| {r['batch_size']} | {r['fixed_lr']:.6g} → {r['scaled_lr']:.6g} | {r['accuracy_delta_pp']:+.4f} | {r['loss_delta']:+.7f} |")
    lines+=['','B=128 是同一原始目录，零差值不代表两次运行达到相同结果。极差缩小也不意味着每个 B 的最终准确率或损失均改善。','','## 3 · 调度及宽度的指定复核','','| 对照方向 | 指标 | 起点 | 终点 | 变化（终点 − 起点） |','|---|---|---:|---:|---:|']
    for r in v['changes']:
        k=r['metric'];a,b=r['reference_value'],r['comparison_value'];delta=r['change'];
        if k in ('parameters','step'): vals=(f'{a:,}',f'{b:,}',f"{delta:+,} ({r['change_pct_of_reference']:+.3f}%)")
        elif k=='train_seconds': vals=(f'{a:.6f} s',f'{b:.6f} s',f"{delta:+.6f} s ({r['change_pct_of_reference']:+.3f}%)")
        elif k=='val_accuracy': vals=(f'{a:.4%}',f'{b:.4%}',f"{r['accuracy_change_pp']:+.4f} pp（净 {r['net_correct_change_of_6000']:+d} / 6,000）")
        else: vals=(f'{a:.8f}',f'{b:.8f}',f'{delta:+.8f}')
        lines.append(f"| {r['reference'].split('/')[-1]} → {r['comparison'].split('/')[-1]} | {k} | {' | '.join(vals)} |")
    lines+=['','减少比例以原方案为分母。例如 S03 更新数减少 `(4220−2323)/4220`；耗时变化以 S02 的实测训练秒数作分母。净答对数由两组验证准确率和固定验证样本数换算，不是两组逐样本分歧数。', '', '## 4 · 网络深度与固定 192 个隐藏神经元', '']
    for dep in [4,6,8]:
        label=f'E03-02/D{dep}'; r=fi[label]; hh=d['cases'][r['case_directory']]['history']; up=['%d→%d：%.7f→%.7f'%(a['epoch'],b['epoch'],a['loss'],b['loss']) for a,b in zip(hh,hh[1:]) if b['loss']>a['loss']]
        lines.append(f"- 等宽 128，D{dep}：第 10 轮训练 Loss {r['loss']:.7f}，验证 Loss {r['val_loss']:.7f}。相邻轮训练 Loss 回升：{'; '.join(up) if up else '无'}。")
    lines+=['','这里的训练 Loss 是当轮各批更新前预测的逐样本加权平均，不是末步模型对整个训练集重新评价的结果。较高的末轮训练 Loss 是结构间对照，不表示其自身的十轮 Loss 持续增长。','','| 隐藏结构（自输入至输出） | 可训练参数 | 训练 Acc | 验证 Acc | 训练 Loss | 验证 Loss | 训练秒 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in d['finals']:
        if r['label'].startswith('E03-03/'):
            widths=r['architecture'].split('x');tag='[128,64]（额外对照）' if r['label'].endswith('baseline') else f"{len(widths)} 层 × {widths[0]}";lines.append(f"| {tag} | {r['parameters']:,} | {r['accuracy']:.3%} | {r['val_accuracy']:.3%} | {r['loss']:.7f} | {r['val_loss']:.7f} | {r['train_seconds']:.4f} |")
    lines+=['','各层参数按 `(输入维度+1)×输出维度`（含 bias），自 784 输入至 10 输出逐层求和，与模型记录逐组核对。固定隐藏神经元总数不固定可训练参数量。','','## 5 · 最低验证损失与末节点', '',
        f"[49 个标签的逐项复核](tables/validation_nodes_49.csv)含最低节点序号、等效 epoch、实际 Step、样本数、该节点准确率、最后节点及终值差。若并列，取第一次达到最低值的实测节点。37 次独立训练中 {nlast} 次最低值首次出现在末节点，{37-nlast} 次较早。",
        f"终值差（final − min）最大的是 **{great['label']}**：第 {great['best_node']} 个验证节点，Step {great['best_step']:,}，等效 Epoch {great['best_epoch']:.4f}，最低 {great['best_val_loss']:.8f}；最后 Step {great['step']:,} 为 {great['val_loss']:.8f}，差 {great['final_minus_best_loss']:.8f}。未按这些最低点更换训练终点或模型。",'', '## 6 · 冻结探针与 GN01 复核','',
        f"E03 各结构共用 256 张固定训练样本：按原训练编号及探针种子 20261207 重建，与 17 份保存的探针文件逐项一致，文件 SHA-256 `{d['probe_sha']}`。联合梯度 RMS 已按 kernel 和 bias 坐标数加权独立重合成，580 条均通过。零激活比例乘 `256×宽度` 还原的零值计数均为整数。",
        '- 诊断采用更新后权重、`training=False`，对这 256 张图的平均交叉熵求一次梯度，不调用优化器。分量 RMS 是该梯度张量的各坐标平方均值开方；不是先对每张图算 RMS 再取平均，也不是 GN01 相对完整梯度的偏差。',
        f"- 联合梯度 RMS 实测最小 {min(r['gradient_rms'] for r in diag):.9g}，最大 {max(r['gradient_rms'] for r in diag):.9g}；精确零值 {sum(r['gradient_rms']==0 for r in diag)} 个。热图仅对正数用对数色标；精确零值保留独立符号，不填伪正数。",
        f"- 首层 / 末隐藏层联合 RMS：170 个结构–轮次。以绝对阈值 {FLOOR:g} 作为除法报告规则（非统计判据）；分母为零或不超过阈值时标记、比值留空、不加 epsilon。本次触发 {sum(r['denominator_status']!='ok' for r in rat)} 个，实测最小分母 {min(r['last_rms'] for r in rat):.9g}。单隐藏层的比值为同一量除自身。",
        '- [逐层实测值与来源行](tables/diagnostics_layers.csv) · [各层 1/5/10 轮、极值及其轮次](tables/diagnostics_layer_summary.csv) · [按轮首末比及标记](tables/diagnostics_ratios.csv)。图中的零激活是样本 × 单元的零输出比例，不能据此计数永久不激活的神经元。',
        f"- GN01 使用先前冻结的第 5 轮模型与 700 次原始观测（每个测量 B 有 100 次）。复算各组绝对 RMSE 后，对 7 个 `ln(B), ln(RMSE)` 点作等权 OLS，斜率 {fit['recalculated_slope']:.10f}，截距 {fit['recalculated_intercept']:.10f}，对数空间 R²={fit['log_space_r_squared']:.8f}，与已归档拟合参数一致（浮点舍入内）。参考幂律在 B=16 锚定，拟合未强制经过该点。GN01 的 B 是测量批大小，不是后续训练矩阵的 B。",'',
        '## 数据精度与复查范围','','CSV 保留原 CSV 可往返的数值精度；派生值用未舍入的原值计算。文中与图中才进行显示舍入。各训练日志已按原始哈希核验，模型只作为完整性校验的字节流，未反序列化。对比不涉及测试集、不构成多种子结论；这里也没有重新计算训练时的梯度。原始组目录为本机被忽略的实验资产，下面的归档表可离线复核上述数值。', '',
        '[原始输入的 519 个 SHA-256](input_sha256.csv) · [全部标签到原始目录的映射](tables/label_sources.csv) · [370 个去重训练节点](tables/history_unique.csv) · [GN01 分组实测与参考曲线](tables/gn01_rmse.csv) · [机器核验记录](verification.json)']
    idx=lines.index('## 数据精度与复查范围')
    panel=['**等宽深度组：直接检查 D4、D6、D8 的两端读数。**', '',
           '| 结构 | 首/末 E1 | 首/末 E5 | 首/末 E10 | E10 首层 RMS | E10 末隐藏层 RMS | E10 首/末层零激活 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    def ratio_text(row):
        if row['denominator_status']=='ok': return f"{row['first_over_last']:.4f}"
        return '—（分母为零）' if row['denominator_status']=='zero' else '—（分母近零）'
    for dep in (4,6,8):
        name=f'E03-02/D{dep}'
        arr=[r for r in rat if name in r['e03_labels'].split(';')]; last=arr[-1]
        layers=[r for r in diag if name in r['e03_labels'].split(';') and r['epoch']==10]
        panel.append(f"| D{dep} | {ratio_text(arr[0])} | {ratio_text(arr[4])} | {ratio_text(last)} | {last['first_rms']:.8f} | {last['last_rms']:.8f} | {layers[0]['relu_zero_fraction']:.2%} / {layers[-1]['relu_zero_fraction']:.2%} |")
    panel+=['','这是同一探针上不同参数张量的每坐标 RMS 比；它不是层间雅可比或因果干预。三组末轮均观察到首层 RMS 大于末隐藏层，仅凭两端比值不能认定训练损失差来自梯度消失、爆炸或“死亡 ReLU”。','']
    lines[idx:idx]=panel
    (out/'AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
