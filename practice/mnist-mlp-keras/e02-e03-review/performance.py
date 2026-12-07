"""Question-led performance pages; all observed metrics come from reconciled history rows."""
import numpy as np
from matplotlib.ticker import MaxNLocator, NullFormatter, FuncFormatter
from evidence import BS, DS, WS
from style import (INK,TEXT,GRID,TEAL,BLUE,RUST,GOLD,SKY,PURPLE,OLIVE,PALETTE,MARK,BUDGET,POLICIES,
                   page,grid,panel,line,legend,batch_axis,epochs,report_table)


def main_pages(d,v,fit,gn):
    r=v['final']; h=lambda label:d['cases'][r[label]['case_directory']]['history']
    f=page(1,'GN01   /   固定模型','测量批越大，梯度误差的均方根越小',
           '冻结第 5 轮的同一个模型。每个 B 从训练集独立抽取 100 批，与完整训练集梯度比较。',
           '来源：GN01 正式归档。左图为绝对误差的双对数坐标；右图基准在 B=16 锚定。B 指测量批大小。')
    gs=grid(f,1,2,top=.735,bottom=.210,wspace=.26); ax,bx=[f.add_subplot(gs[i]) for i in range(2)]
    vals=lambda k:np.array([float(z[k]) for z in gn]); measured=vals('measured_rmse');xx=np.geomspace(16,1024,180);curve=np.exp(fit['intercept'])*xx**fit['slope']
    ax.plot(xx,curve,color=GOLD,lw=1.7,ls='--',label=f"幂律拟合：斜率 {fit['slope']:.4f}");ax.scatter(BS,measured,s=42,color=TEAL,edgecolors='white',linewidth=.6,label='实测 RMSE',zorder=3)
    ax.set_yscale('log');ax.set_yticks([.15,.25,.5,1,1.5],labels=['0.15','0.25','0.5','1','1.5']);ax.yaxis.set_minor_formatter(NullFormatter());ax.set_ylim(.144,1.62);batch_axis(ax,BS);ax.legend(loc='upper right',fontsize=9.4);panel(ax,'A   实测及等权对数拟合','绝对误差 RMSE')
    bx.axhline(0,color=INK,lw=.9,ls=':');line(bx,BS,vals('measured_pct_from_reference'),TEAL,'o','实测');line(bx,BS,vals('fit_pct_from_reference'),GOLD,'D','拟合',ls='--');line(bx,BS,vals('fpc_pct_from_reference'),BLUE,'s','有限总体参考',ls=':');batch_axis(bx,BS);panel(bx,'B   相对 1/√B 参考的偏离','相对锚定参考的偏离（%）');bx.legend(loc='lower right',fontsize=9)
    yield '01_gradient_noise',f

    f=page(2,'E02-01  /  E02-02','固定训练轮数和更新数，得到的批大小排序不同',
           '每种预算均保留全部七组。两条曲线叠加在同一坐标上；B=128 是复用的同一训练。',
           '指标为最后一个实测验证节点。固定轮数：每组均处理 540,000 张次；固定步数：每组均更新 4,220 次。')
    gs=grid(f,1,2,bottom=.205); axs=[f.add_subplot(gs[i]) for i in range(2)]
    for i,(text,c,m) in enumerate(BUDGET):
        family=('E02-01','E02-02')[i];a=[r[f'{family}/B{b}'] for b in BS]
        for ax,k,scale in zip(axs,('val_accuracy','val_loss'),(100,1)):
            line(ax,BS,[z[k]*scale for z in a],c,m,ls='-' if i==0 else '--',ms=6-i*2,mfc='white' if i==0 else c);batch_axis(ax,BS)
    for ax,t,yl in zip(axs,('A   最终验证准确率','B   最终验证损失'),('准确率（%）','稀疏交叉熵')):panel(ax,t,yl)
    legend(f,BUDGET,y=.109,lines=['-','--'],hollow=(0,));yield '02_budgets',f

    f=page(3,'E02-01  /  E02-02','吞吐量、更新预算与耗时需要一起读',
           '训练秒数不含验证及诊断。右下每个点是一组训练，标注为 B；性能轴采用同一验证集。',
           '耗时为单次本机实测，不是硬件基准。固定步数的处理量从 67,520 到 4,299,792 张次；两预算在 B=128 相同。')
    gs=grid(f,2,2,top=.735,bottom=.202,hspace=.94,wspace=.28);axs=[f.add_subplot(gs[i]) for i in range(4)]
    for i,(_,c,m) in enumerate(BUDGET):
        fam=['E02-01','E02-02'][i]; ar=[r[f'{fam}/B{b}'] for b in BS]
        for ax,k,scale in zip(axs[:3],('samples_per_second','step','train_seconds'),(.001,1,1)):
            line(ax,BS,[z[k]*scale for z in ar],c,m,ls='-' if i==0 else '--',ms=5-i,mfc='white' if not i else c);batch_axis(ax,BS)
        axs[3].scatter([z['train_seconds'] for z in ar],[100*z['val_accuracy'] for z in ar],color=c,marker=m,s=27,facecolors='none' if not i else c,zorder=3)
        # Label the near-coincident (4 s, 97.1%) observations on opposite sides.
        offsets=([(6,-7),(5,5),(5,6),(10,-7),(-8,9),(16,-10),(-13,-6)] if not i
                 else [(6,4),(-16,4),(12,7),(0,0),(6,-8),(5,5),(6,5)])
        for b,z,(dx,dy) in zip(BS,ar,offsets):
            if i and b==128: continue  # Both budgets point to the same run.
            leader = dict(arrowstyle='-',color=c,lw=.55,shrinkA=1,shrinkB=3) if abs(dx)>=10 else None
            axs[3].annotate(str(b),(z['train_seconds'],100*z['val_accuracy']),xytext=(dx,dy),
                            textcoords='offset points',ha='center',va='center',color=c,fontsize=8,
                            arrowprops=leader)
    for ax,t,y in zip(axs,('A   样本吞吐量','B   参数更新数','C   实际训练耗时','D   耗时与最终验证准确率'),('千张次 / 训练秒','更新数（对数）','训练秒','最终验证准确率（%）')):panel(ax,t,y)
    axs[1].set_yscale('log');axs[1].set_yticks([500,2000,10000,30000],labels=['500','2,000','10,000','30,000']);axs[1].yaxis.set_minor_formatter(NullFormatter());axs[3].set(xlabel='训练秒',xlim=(0,22),ylim=(95.9,98.05));legend(f,BUDGET,y=.105,lines=['-','--'],hollow=(0,));yield '03_throughput',f

    f=page(4,'E02-03A   /   配对差','线性缩放缩小了七组终值的极差，但各 B 的变化不同',
           '上排为固定 10 轮的终值，下排为同一 B 的“缩放 - 固定”。准确率差用百分点，损失差用原单位。',
           '两个 B=128 标签引用同一训练。其余点为对应配置各自的单种子训练。完整差值与极值位置见配对表。')
    gs=grid(f,2,2,top=.733,bottom=.200,hspace=.92,wspace=.29); axs=[f.add_subplot(gs[i]) for i in range(4)];pr=v['pairs']
    for i,(name,c,m) in enumerate(POLICIES):
        mode=['fixed','scaled'][i]
        for ax,k,mul in zip(axs[:2],['accuracy','loss'],[100,1]):line(ax,range(7),[z[mode+'_'+k]*mul for z in pr],c,m,ls='-' if i==0 else '--')
    for ax,k in zip(axs[2:],['accuracy_delta_pp','loss_delta']):
        ax.axhline(0,color=INK,linewidth=.9);val=[z[k] for z in pr];ax.vlines(range(7),0,val,color=GOLD,lw=1.8);ax.scatter(range(7),val,color=GOLD,s=28,zorder=4);ax.scatter([3],[0],s=45,facecolors='white',edgecolors=INK,zorder=5)
    for ax,t,y in zip(axs,('A   准确率终值','B   损失终值','C   准确率配对差','D   损失配对差'),('准确率（%）','验证 Loss','差值（百分点）','差值（Loss）')):
        panel(ax,t,y); ax.set(xticks=range(7),xticklabels=BS,xlim=(-.28,6.28),xlabel='批大小 B')
    legend(f,POLICIES,y=.104,lines=['-','--']);yield '04_linear_scaling',f

    f=page(5,'E02-03B   /   动态调度','减少学习率与增大批量：验证轨迹和成本',
           '三组均跑满 10 轮。S01 固定 LR 与 B；S02 在第 4、7 轮降 LR；S03 在同两轮把 B 增至 256、512。',
           '下表的“最低”指 10 个验证节点中第一次达到的最低损失。S02 与 S03 的最终准确率相差 4 / 6,000 个净答对数。')
    gs=grid(f,2,2,top=.746,bottom=.105,height_ratios=[2.6,1.0],hspace=.58);a,b=(f.add_subplot(gs[0,i]) for i in range(2));styles=[('S01 固定',BLUE,'o'),('S02 降 LR',TEAL,'s'),('S03 增 B',GOLD,'D')];table=[]
    for i,(tag,c,m) in enumerate(styles):
        key='E02-03B/'+tag[:3];z=r[key];hh=h(key);xx=[row['epoch'] for row in hh];line(a,xx,[q['val_loss'] for q in hh],c,m,tag,ms=4.4);line(b,xx,[q['val_accuracy']*100 for q in hh],c,m,ms=4.4);a.scatter([z['best_epoch']],[z['best_val_loss']],s=93,edgecolors=c,facecolors='none',linewidths=1.3,zorder=4)
        table.append([tag,f"{z['val_accuracy']:.3%}",f"{z['val_loss']:.5f}",f"{z['best_val_loss']:.5f}  (E{int(z['best_epoch'])})",f"{z['step']:,}",f"{z['train_seconds']:.3f}"])
    for ax in (a,b):
        epochs(ax)
        for x in (4,7): ax.axvline(x,color=FRAME_COLOR,ls=':',lw=.8,zorder=0)
    panel(a,'A   验证损失；圈标最低节点','验证 Loss');panel(b,'B   验证准确率','准确率（%）');a.legend(fontsize=8.5,loc='upper right');report_table(f.add_subplot(gs[1,:]),['策略','最终验证 Acc','最终验证 Loss','最低验证 Loss（轮）','更新数','训练秒'],table,weights=[1.23,1.05,1.1,1.45,.84,.83],fontsize=10)
    yield '05_schedules',f

    f=page(6,'E03-01   /   网络宽度','两个隐藏层加宽，参数和计算成本如何变化？',
           '两个隐藏层宽度相同。所有结构处理 540,000 张次、执行 4,220 次更新，验证集与种子固定。',
           'W256→W512：参数净增 400,384，训练时间约翻倍；最终净答对数相差 5 / 6,000。空心菱形为最低验证 Loss。')
    gs=grid(f,2,2,top=.733,bottom=.176,hspace=.84,wspace=.29); axs=[f.add_subplot(gs[i]) for i in range(4)]; vals=[r[f'E03-01/W{w}'] for w in WS]
    for j,(ax,k,scale,t,y) in enumerate(zip(axs,['parameters','train_seconds','val_accuracy','val_loss'],[.001,1,100,1],
                  ['A   可训练参数','B   训练耗时','C   最终验证准确率','D   最终及最低验证损失'],['参数（千个）','训练秒','准确率（%）','验证 Loss'])):
        xx=range(5);line(ax,xx,[z[k]*scale for z in vals],TEAL,'o');ax.set(xticks=xx,xticklabels=WS,xlabel='每层宽度',xlim=(-.25,4.25));panel(ax,t,y)
        if j==3:ax.plot(xx,[z['best_val_loss'] for z in vals],color=GOLD,ls='--',marker='D',ms=4.5,mfc='white')
    yield '06_network_width',f

    f=page(7,'E03-02   /   网络深度','在每层 128 单元时，6 层和 8 层的末轮训练损失高于 4 层',
           '训练损失按当轮实际样本加权；验证损失来自轮末权重。放大面板保留最后四轮的真实点。',
           'D6 在 E7→8、D8 在 E9→10 有局部回升。这是该次轨迹的事实，不能由此断定优化失败或指定梯度机制。')
    gs=grid(f,1,3,top=.706,bottom=.222,wspace=.31,width_ratios=[1,1,1]);axs=[f.add_subplot(gs[i]) for i in range(3)]; sts=[]
    for i,dep in enumerate(DS):
        hh=h(f'E03-02/D{dep}');x=np.arange(1,11);c=PALETTE[i];m=MARK[i];sts.append((f'{dep} 层',c,m));
        for ax,k in zip(axs[:2],['loss','val_loss']):line(ax,x,[z[k] for z in hh],c,m,ms=3.9)
        if dep>=4:line(axs[2],x[6:],[z['loss'] for z in hh[6:]],c,m,ms=5)
    for ax,t,y in zip(axs,('A   每轮训练损失','B   每轮验证损失','C   训练末段放大'),('训练 Loss','验证 Loss','训练 Loss')):panel(ax,t,y);epochs(ax)
    axs[2].set(xticks=[7,8,9,10],xlim=(6.8,10.2));legend(f,sts,y=.122);yield '07_network_depth',f

    f=page(8,'E03-03   /   固定神经元数','同为 192 个隐藏单元，并不具有相同的参数预算',
           '前六种结构等分 192 个单元；[128,64] 是非等宽的额外基线。各行均为第 10 轮实测。',
           '隐藏结构按“层数 × 宽度”。浅条从零起，分别按本列的最大参数量、最大训练秒数定标；两列不共用单位。')
    gs=grid(f,1,1,left=.063,right=.948,top=.752,bottom=.150);ax=f.add_subplot(gs[0]); rt=[]
    for dep in [*DS,None]:
        z=r['E03-03/'+('baseline' if dep is None else f'D{dep}')];id='[128,64] · 对照' if dep is None else f'{dep} 层 × {192//dep}';rt.append([id,f"{z['parameters']:,}",f"{z['accuracy']:.3%}",f"{z['val_accuracy']:.3%}",f"{z['loss']:.5f}",f"{z['val_loss']:.5f}",f"{z['train_seconds']:.3f}"])
    report_table(ax,['隐藏结构','可训练参数','训练 Acc','验证 Acc','训练 Loss','验证 Loss','训练秒'],rt,weights=[1.57,1.12,1,1,1,1,.85],highlight=[6],fontsize=12.1,
                 barcols={j:([z[k] for z in d['finals'] if z['label'].startswith('E03-03/')],c)
                          for j,k,c in [(1,'parameters','#D8EAE6'),(6,'train_seconds','#E2E9F2')]})
    yield '08_fixed_192',f


FRAME_COLOR='#9DA8AB'
