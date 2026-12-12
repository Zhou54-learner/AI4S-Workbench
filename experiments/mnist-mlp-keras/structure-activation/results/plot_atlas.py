"""Rebuild the vector atlas from published CSVs, with native PDF page destinations."""
import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import Name, PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/'practice/mnist-mlp-keras/e02-e03-review'))
from style import BLUE, FRAME, GOLD, GRID, INK, OLIVE, PURPLE, RUST, SKY, TEAL, TEXT, configure, legend, panel, report_table

DEPTHS = (1,2,3,4,6,8)
EPOCHS = (0,1,5,10)
ACT = [('linear','Linear',BLUE,'o'),('sigmoid','Sigmoid',GOLD,'s'),('tanh','Tanh',PURPLE,'^'),
       ('relu','ReLU',TEAL,'D'),('leaky_relu','Leaky ReLU',SKY,'v'),('gelu','GELU',RUST,'P')]
A = [(f'D{d}',c,m) for d,c,m in zip(DEPTHS,(PURPLE,BLUE,SKY,TEAL,OLIVE,GOLD),('o','s','^','D','v','P'))]+[('baseline',INK,'X')]
OLD_PDF = '../../../../practice/mnist-mlp-keras/e02-e03-review/results/track_a_atlas.pdf'
PROFILES = [('z_rms','激活前信号','z 的 RMS','线性组合 z = 输入 × kernel + bias。'),
            ('h_rms','激活后信号','h 的 RMS','h 为隐藏层激活函数的输出。'),
            ('dz_rms','激活前梯度','dL/dz 的 RMS','L 为固定 256 张训练探针交叉熵的均值。'),
            ('dh_rms','激活后梯度','dL/dh 的 RMS','导数取自相同的前向计算路径。'),
            ('gradient_rms','联合参数梯度','联合梯度 RMS','kernel 与 bias 的平方和相加，再除以两者的总坐标数并开方。'),
            ('kernel_rms','权重梯度','kernel 梯度 RMS','只对本层 kernel 的输入维数 × 输出维数个坐标计算。'),
            ('bias_rms','偏置梯度','bias 梯度 RMS','只对本层 bias 的输出维数个坐标计算。')]


def read_table(tables,name):
    with (tables/(name+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def page(num, topic, title, sub, foot):
    f=plt.figure(figsize=(12.2,7.15))
    f.text(.061,.958,'MNIST   /   MLP     ·     '+topic,weight='bold',size=9.5,color=TEXT)
    f.text(.946,.958,f'补充图册   /   {num:02d}  ·  13',ha='right',size=9.5,color=TEXT)
    f.text(.060,.880,title,size=21.5,weight='bold')
    f.text(.062,.824,sub,size=10.7,color=TEXT)
    f.add_artist(Line2D([.062,.947],[.068,.068],transform=f.transFigure,lw=.7,color=GRID))
    f.text(.062,.029,foot,size=9.1,color=TEXT)
    return f


def index_page():
    f=page(1,'联读索引','与 12 月 7 日图册联读','单种子 42   /   E03-04 近似等参数量   /   E04-01 定宽激活对照',
           '页码可点击跳转。离线跨册跳转使用仓库相对路径。表格入口位于本图册同目录的 tables/。')
    cols=(.063,.205,.396,.730)
    for x,t in zip(cols,('12 月 7 日图册','本册','读图问题','复查数据')):
        f.text(x,.730,t,color=TEXT,size=10,weight='bold')
    entries=[(2,'第 2–5 页','训练预算',2,'第 2 页','步数、样本与成本','固定每轮 422 次更新后，计时如何拆分？','summary.csv'),
             (6,'第 6–8 页','结构对照',3,'第 3–4 页','结构曲线与三种约束','固定宽度、单元数或参数量时，\n同一深度分别对应什么结构？','constraints.csv'),
             (7,'第 7 页','深度曲线',5,'第 5–6 页','同深度的六种激活','用哪一条 ReLU 曲线作同深度对照？\n训练指标和验证指标在哪个时点测得？','activation_vs_relu.csv'),
             (9,'第 9–13 页','分层诊断',7,'第 7–13 页','四个时点的层剖面','从 E0 到 E10，哪一层、哪一种量改变？\n如何对齐两册共有的观测？','diagnostics_layers.csv')]
    for i,(old,oldtext,oldsub,new,newtext,newsub,question,table) in enumerate(entries):
        y=.651-i*.131
        f.add_artist(Line2D([.062,.947],[y+.051,y+.051],transform=f.transFigure,lw=.7,color=GRID))
        for x,text,link,small in ((cols[0],oldtext,'old:'+str(old),oldsub),(cols[1],newtext,'new:'+str(new),newsub)):
            f.text(x,y,text,size=12,color=TEAL,weight='bold',url=link)
            f.text(x,y-.042,small,size=9.0,color=TEXT)
        f.text(cols[2],y-.006,question,size=10.0,va='center',linespacing=1.5)
        f.text(cols[3],y-.009,table,size=9.7,color=BLUE,url='tables/'+table)
    f.text(.063,.124,'四组重跑逐轮对齐',size=10,weight='bold')
    f.text(.227,.124,'rerun_history.csv',size=10,color=BLUE,url='tables/rerun_history.csv')
    f.text(.390,.124,'rerun_diagnostics.csv',size=10,color=BLUE,url='tables/rerun_diagnostics.csv')
    f.text(.602,.124,'E0 只测探针。验证从 E1 开始。',size=10,color=TEXT)
    return f


def budget(summary):
    f=page(2,'E03-04  /  参数与成本','109,386 参数预算下的结构与实测耗时','六种等宽结构和一项不等宽基线。参数数目包含所有 Dense 层的偏置。',
        'Δ 为相对 109,386 的百分比。训练计时含取批、更新和首次追踪。验证与探针分列，计时不含文件写入。')
    ax=f.add_axes([.06,.188,.883,.555])
    rows=[]
    for name,_,_ in A:
        r=summary['E03-04/'+name]
        dims=r['architecture'].split('x')
        arch=f'{len(dims)} × {dims[0]}' if name!='baseline' else '128 → 64'
        rows.append([name,arch,f"{int(r['parameters']):,}",f"{float(r['budget_offset_pct']):+.3f}%",f"{int(r['final_step']):,}",
                     *[f'{float(r[k]):.3f}' for k in ('train_seconds','validation_seconds','diagnostic_seconds')]])
    report_table(ax,['配置','隐藏层','参数量','Δ 预算','更新数','训练 / s','验证 / s','探针 / s'],rows,
                 weights=[1,1.25,1.2,1.15,.95,1.15,1.05,1.05],highlight=(6,),fontsize=11.3)
    f.text(.063,.13,'每项均有 10 个轮末验证节点。基线行单列。逐轮累计计时见 history.csv。',size=10.2,color=TEXT)
    return f


def curve(ax,rows,field,color,marker,label=None,ls='-',lw=1.4):
    factor=100 if 'accuracy' in field else 1
    ax.plot([int(r['epoch']) for r in rows],[factor*float(r[field]) for r in rows],color=color,marker=marker,ls=ls,
            ms=3.8,lw=lw,mew=.7,label=label)
    ax.set(xticks=[1,3,5,7,10],xlim=(.75,10.25))


def a_curves(hist):
    f=page(3,'E03-04  /  轮末轨迹','近似等参数量下的训练与验证曲线','预算 109,386 个参数。D 为隐藏层数，各等宽结构的实际层宽见第 2 页。',
        '训练值按更新前预测、以样本数加权。验证值取轮末更新后的 6,000 张图像。横轴为轮次，准确率以 % 表示。')
    grid=f.add_gridspec(2,2,left=.10,right=.946,bottom=.184,top=.736,wspace=.26,hspace=.53)
    for i,(field,title,unit) in enumerate((('loss','训练损失','交叉熵'),('val_loss','验证损失','交叉熵'),
                                           ('accuracy','训练准确率','准确率 / %'),('val_accuracy','验证准确率','准确率 / %'))):
        ax=f.add_subplot(grid[i//2,i%2]); panel(ax,title,y=unit)
        for name,c,m in A:
            curve(ax,hist['E03-04/'+name],field,c,m,ls='--' if name=='baseline' else '-')
    legend(f,A,y=.105,lines=['-']*6+['--'])
    return f


def constraints(rows):
    f=page(4,'E03-04  /  三种约束','固定宽度、固定单元数与近似固定参数量','各点为对应深度的第 10 轮。两行内分别共享纵轴。12 月 7 日原值与本次重跑分标。',
        'D2 的菱形表示 [128, 64] 基线。固定宽度 128 的三次重跑以空心圈叠加。来源映射及精确数据见 constraints.csv。')
    grid=f.add_gridspec(2,3,left=.098,right=.946,bottom=.183,top=.735,wspace=.25,hspace=.52)
    items=[('width128','固定宽度 128'),('total192','固定 192 个隐藏单元'),('near109386','参数预算 109,386')]
    for i,(field,ylabel,factor) in enumerate((('val_accuracy','验证准确率 / %',100),('val_loss','验证交叉熵',1))):
        first=None
        for k,(kind,title) in enumerate(items):
            ax=f.add_subplot(grid[i,k],sharey=first)
            if first is None: first=ax
            panel(ax,title if i==0 else '',y=ylabel if k==0 else None,x='隐藏层数' if i==1 else None)
            if k: ax.tick_params(labelleft=False)
            for date,c,m,ls in [('2026-12-07',PURPLE,'s','--'),('2026-12-12',TEAL,'o','-')]:
                subset=[r for r in rows if r['constraint']==kind and r['acquisition']==date]
                if not subset: continue
                repeat=k==0 and date=='2026-12-12'
                ax.plot([int(r['depth']) for r in subset],[float(r[field])*factor for r in subset],ls='none' if repeat else ls,
                        marker=m,mfc='none' if repeat else c,color=c,ms=8 if repeat else 4.5,mew=1.1,lw=1.4)
            if k==2:
                base=next(r for r in rows if r['constraint']=='baseline')
                ax.plot(2,factor*float(base[field]),marker='D',ms=5,color=INK,ls='none')
            ax.set(xticks=DEPTHS,xlim=(.6,8.4))
    handles=[Line2D([],[],color=PURPLE,marker='s',ls='--',label='12 月 7 日原值'),Line2D([],[],color=TEAL,marker='o',label='本次等参数预算'),
        Line2D([],[],color=TEAL,marker='o',mfc='none',ls='none',label='本次定宽重跑'),Line2D([],[],color=INK,marker='D',ls='none',label='本次不等宽基线')]
    f.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.101),ncol=4,fontsize=9.3)
    return f


def b_curves(hist,validation):
    word='验证' if validation else '训练'
    num=5 if validation else 6
    f=page(num,'E04-01  /  激活与深度',f'六种激活的{word}轨迹',
        '每层宽度 128。同一列的六个模型共享逐元素相同的初始权重。同深度 ReLU 为对照。',
        '每列对应一个深度。两行的量纲分别为交叉熵与准确率（%）。逐轮原值见 history.csv，同深度差值见 activation_vs_relu.csv。')
    grid=f.add_gridspec(2,3,left=.097,right=.946,bottom=.188,top=.734,wspace=.22,hspace=.45)
    for i,(field,unit) in enumerate((('loss',word+'交叉熵'),('accuracy',word+'准确率 / %'))):
        first=None
        for k,d in enumerate((2,4,8)):
            ax=f.add_subplot(grid[i,k],sharey=first)
            if first is None: first=ax
            panel(ax,f'{d} 层 × 128' if i==0 else '',y=unit if k==0 else None,x='轮次' if i==1 else None)
            if k: ax.tick_params(labelleft=False)
            for act,label,c,m in ACT:
                curve(ax,hist[f'E04-01/D{d}-{act}'],('val_' if validation else '')+field,c,m,lw=1.9 if act=='relu' else 1.35)
    legend(f,[(l,c,m) for _,l,c,m in ACT],y=.105)
    return f


def profile(num,spec,diagnostics):
    field,title,ylabel,definition=spec
    grad=field not in ('z_rms','h_rms')
    sub=definition+' 横向为探针时点，纵向为隐藏层数。'
    foot=('正值保留原量级，对数轴。× 为精确零，空心方框为缺测。' if grad else '纵轴为线性尺度。z、h 的均值与总体标准差另见分层表。')
    foot+='层号 1 靠近输入。E0 在首次更新前。'
    f=page(num,'E04-01  /  固定探针',title+'沿隐藏层的分布',sub,foot)
    grid=f.add_gridspec(3,4,left=.113,right=.946,top=.745,bottom=.177,wspace=.19,hspace=.38)
    relevant=[float(r[field]) for r in diagnostics if r['case'].startswith('E04-01/') and int(r['epoch']) in EPOCHS and r[field]!='']
    if grad:
        pos=[v for v in relevant if v>0]; low, high=min(pos),max(pos)
        bounds=(10**(math.log10(low)-.21),10**(math.log10(high)+.26))
    else:
        bounds=(0,max(relevant)*1.08)
    data={(r['case'],int(r['epoch']),int(r['layer'])):r for r in diagnostics}
    for i,d in enumerate((2,4,8)):
        for j,epoch in enumerate(EPOCHS):
            ax=f.add_subplot(grid[i,j]); ax.set_ylim(bounds)
            if grad:
                ax.set_yscale('log')
                ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'1e{round(math.log10(v))}'))
                ax.yaxis.set_minor_formatter(NullFormatter())
            else: ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.grid(axis='y'); ax.tick_params(labelsize=8)
            if i==0: ax.set_title(f'E{epoch}'+('  初始化' if epoch==0 else '  轮末'),loc='left',size=11.2,weight='bold',pad=6)
            if j: ax.tick_params(labelleft=False)
            else: ax.set_ylabel(f'{d} 层\n{ylabel}',size=9.0)
            ax.set(xlim=(.7,d+.3),xticks=list(range(1,d+1)))
            for act,label,c,marker in ACT:
                xs=np.arange(1,d+1)
                raw=[data[f'E04-01/D{d}-{act}',epoch,int(x)][field] for x in xs]
                y=np.array([float(v) if v!='' else np.nan for v in raw]); missing=~np.isfinite(y); zero=(y==0) & grad
                ax.plot(xs,np.where(zero,np.nan,y),color=c,marker=marker,lw=1.1,ms=3.1,mew=.6)
                for mask,symbol,offset in ((zero,'x',.033),(missing,'s',.09)):
                    if np.any(mask): ax.plot(xs[mask],[offset]*sum(mask),ls='none',marker=symbol,mfc='none',color=c,
                                             transform=ax.get_xaxis_transform(),ms=4.0)
    legend(f,[(l,c,m) for _,l,c,m in ACT],y=.105)
    return f


def native_links(pdf):
    # Matplotlib creates rectangles for URL-marked text. Replace atlas page targets with
    # PDF GoTo and relative GoToR actions, which also work in an offline checkout.
    document=pdf._ensure_file()
    for _,annotations in document._annotations:
        for annotation in annotations:
            action=annotation.get('A',{})
            uri=action.get('URI','')
            if uri.startswith('new:'):
                idx=int(uri[4:])-1
                annotation['A']={'S':Name('GoTo'),'D':[document.pageList[idx],Name('Fit')]}
            elif uri.startswith('old:'):
                idx=int(uri[4:])-1
                annotation['A']={'S':Name('GoToR'),'F':OLD_PDF,'D':[idx,Name('Fit')]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path,help='New PDF path')
    p.add_argument('--tables',type=Path,default=HERE/'tables')
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    configure()
    from collections import defaultdict
    hist=defaultdict(list)
    for row in read_table(args.tables,'history'): hist[row['case']].append(row)
    summary={r['case']:r for r in read_table(args.tables,'summary')}
    diag=read_table(args.tables,'diagnostics_layers')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    meta=dict(Title='MNIST MLP ｜ 结构与激活补充实验',Author='AI4S Workbench',Creator='Matplotlib',CreationDate=None,ModDate=None)
    with PdfPages(args.output,metadata=meta) as pdf:
        def save(fig):
            pdf.savefig(fig); plt.close(fig)
        save(index_page()); save(budget(summary)); save(a_curves(hist)); save(constraints(read_table(args.tables,'constraints')))
        save(b_curves(hist,True)); save(b_curves(hist,False))
        for n,spec in enumerate(PROFILES,7): save(profile(n,spec,diag))
        native_links(pdf)
    print(args.output)


if __name__=='__main__':
    main()
