"""One fixed probe, five complementary views. Categorical zeros never enter a logarithm."""
from collections import defaultdict
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
import numpy as np
from evidence import DS,WS,FLOOR
from style import page,grid,panel,line,legend,epochs,INK,TEXT,TEAL,BLUE,GOLD,RUST,PURPLE,PALETTE,MARK

FAMILIES=[('E03-01',[f'W{w}' for w in WS],'等宽双层'),('E03-02',[f'D{v}' for v in DS],'每层 128'),
          ('E03-03',[*[f'D{v}' for v in DS],'baseline'],'总数 192')]


def label(family,tag):
    if tag=='baseline': return '[128,64]'
    if family=='E03-03': return f'{tag[1:]}×{192//int(tag[1:])}'
    return tag


def by_label(records):
    groups=defaultdict(list)
    for r in records:
        for name in r['e03_labels'].split(';'): groups[name].append(r)
    return groups


def layout_rows(spec,groups,field):
    fam,tags,_=spec;current=0;rows=[];names=[];starts=[];mids=[]
    for t in tags:
        rr=groups[f'{fam}/{t}']; depth=rr[0]['depth'];starts.append(current);mids.append(current+depth/2);names.append(label(fam,t))
        rows.extend(np.array([r[field] for r in rr]).reshape(10,depth).T);current+=depth
    return np.array(rows),starts,mids,names


def heat(ax,matrix,norm,cmap,starts,mids,names,gutter=.24):
    # Blank space separates architectures; unlike a white cell with × it is not an observation.
    height, width = matrix.shape
    for i,(start,end) in enumerate(zip(starts,[*starts[1:],height])):
        part = matrix[start:end]; top = start+i*gutter
        ax.pcolormesh(np.arange(width+1)+.5,top+np.arange(end-start+1),np.ma.masked_equal(part,0),
                      cmap=cmap,norm=norm,shading='flat',rasterized=False,edgecolors='face',linewidth=.12)
        yy,xx=np.where(part==0)
        if len(xx): ax.scatter(xx+1,top+yy+.5,marker='x',color=INK,s=15,zorder=3)
    ticks=[mid+i*gutter for i,mid in enumerate(mids)]
    ax.set(xlim=(.5,10.5),ylim=(height+(len(starts)-1)*gutter,0),xticks=[1,3,5,7,10],yticks=ticks,yticklabels=names,xlabel='Epoch')
    ax.tick_params(axis='y',length=0,pad=4,labelsize=9.4);ax.spines[['left','bottom']].set_visible(False)


def bar(f,norm,cmap,box,title):
    cax=f.add_axes(box);sm=mpl.cm.ScalarMappable(norm=norm,cmap=cmap); cb=f.colorbar(sm,cax=cax,orientation='horizontal');cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face');cb.outline.set_visible(False);
    ticks=[x for x in (1e-5,1e-4,1e-3,1e-2,1e-1) if norm.vmin<=x<=norm.vmax];cb.set_ticks(ticks,labels=[f'{x:g}' for x in ticks]);cb.minorticks_off();cb.ax.tick_params(labelsize=8);cb.set_label(title,size=9,labelpad=1)


def log_with_zero(ax,x,y,color,marker):
    x=np.asarray(x);y=np.asarray(y,dtype=float);pos=np.where(y>0,y,np.nan)
    line(ax,x,pos,color,marker,ms=4.2)
    if np.any(y==0):ax.scatter(x[y==0],np.full(np.count_nonzero(y==0),.018),transform=ax.get_xaxis_transform(),marker='x',color=INK,s=19)


def diagnostic_pages(d):
    diag=d['diagnostics']; g=by_label(diag);ratio=by_label(d['ratios']);cmap=mpl.colormaps['viridis'].copy();cmap.set_bad('white');
    values=np.array([r['gradient_rms'] for r in diag]);norm=mpl.colors.LogNorm(vmin=values[values>0].min(),vmax=values.max())
    f=page(9,'E03   /   固定探针','同一对数色标下，观察所有结构的逐层梯度',
           '一格 = 一轮 × 一个隐藏层；同一结构块内从上往下是第 1 层到末隐藏层。跨栏共用同一尺度。',
           '每格为 256 张固定训练样本的联合 Gradient RMS。精确零值单列为 ×，本次无零值。W128 与 D2 是同源的重复视图。')
    gs=grid(f,1,3,top=.712,bottom=.263,left=.105,right=.947,wspace=.50)
    for i,sp in enumerate(FAMILIES):
        ax=f.add_subplot(gs[i]);mat,starts,mids,names=layout_rows(sp,g,'gradient_rms');heat(ax,mat,norm,cmap,starts,mids,names);ax.set_title('ABC'[i]+'   '+sp[2],loc='left',size=12.4,weight='bold',pad=8)
    bar(f,norm,cmap,[.347,.155,.31,.020],'联合梯度 RMS（对数色标）');yield '09_gradient_heatmaps',f

    f=page(10,'E03   /   层深剖面','第 1、5、10 轮：梯度 RMS 沿隐藏层如何变化？',
           '每个点是一层；每一行是一种结构矩阵，每一列是一轮。九个面板采用相同的对数纵轴。',
           '横轴从输入侧的第 1 隐藏层起。单层结构只有一个点；图中连接相邻实测层，不补缺失层或中间轮。')
    gs=grid(f,3,4,left=.10,right=.95,top=.732,bottom=.145,hspace=.39,wspace=.25,width_ratios=[1,1,1,.65])
    for i,(fam,tags,ftitle) in enumerate(FAMILIES):
        for j,ep in enumerate((1,5,10)):
            ax=f.add_subplot(gs[i,j]);
            for k,t in enumerate(tags):
                selected=[r for r in g[f'{fam}/{t}'] if r['epoch']==ep]; log_with_zero(ax,[r['layer'] for r in selected],[r['gradient_rms'] for r in selected],PALETTE[k],MARK[k])
            ax.set(yscale='log',ylim=(6.0e-5,6.1e-2));ax.set_yticks([1e-4,1e-3,1e-2],labels=['0.0001','0.001','0.01']);ax.yaxis.set_minor_formatter(NullFormatter());ax.grid(axis='y');ax.tick_params(labelsize=8)
            if i==0:ax.set(xlim=(.82,2.18),xticks=[1,2],title=f'Epoch {ep}')
            else:ax.set(xlim=(.64,8.35),xticks=[1,2,4,6,8])
            if i==2:ax.set_xlabel('隐藏层序号',fontsize=9,labelpad=2)
            if j:ax.tick_params(labelleft=False)
            else:ax.set_ylabel(ftitle+'\n梯度 RMS',fontsize=9)
        la=f.add_subplot(gs[i,3]);la.axis('off'); handles=[Line2D([],[],color=PALETTE[k],marker=MARK[k],lw=1,ms=4,label=label(fam,t)) for k,t in enumerate(tags)]
        la.legend(handles=handles,loc='center left',ncol=2,fontsize=8.5,handlelength=1.15,columnspacing=.6,handletextpad=.35,borderaxespad=0)
    yield '10_layer_profiles',f

    f=page(11,'E03   /   首末层比值','首层与末隐藏层的梯度比值随训练轮次变化',
           '比值 = 首层联合梯度 RMS / 末隐藏层联合梯度 RMS。虚线 1 表示两端相等，不是模型稳定性的判据。',
           '分母为 0 或 ≤ 1e-12 时留空并在轴底标 ×，不加 epsilon。本次 170 个去重节点均可计算；单隐藏层恒为 1。')
    gs=grid(f,1,3,left=.080,right=.965,top=.70,bottom=.325,wspace=.22)
    for i,(fam,tags,title) in enumerate(FAMILIES):
        ax=f.add_subplot(gs[i]);ax.axhline(1,color=INK,lw=.9,ls='--');
        for k,t in enumerate(tags):
            series=ratio[f'{fam}/{t}'];x=np.array([r['epoch'] for r in series]);y=np.array([float('nan') if r['first_over_last']=='' else r['first_over_last'] for r in series]);
            log_with_zero(ax,x,y,PALETTE[k],MARK[k]);bad=~np.isfinite(y)
            if bad.any():ax.scatter(x[bad],np.full(bad.sum(),.018),transform=ax.get_xaxis_transform(),c=RUST,marker='x')
        ax.set(yscale='log',ylim=(.135,5.8));ax.set_yticks([.2,.5,1,2,5],labels=['0.2','0.5','1','2','5']);ax.yaxis.set_minor_formatter(NullFormatter());epochs(ax);panel(ax,'ABC'[i]+'   '+title,'首 / 末（对数）' if i==0 else None)
        handles=[Line2D([],[],color=PALETTE[k],marker=MARK[k],ms=4,lw=1.3,label=label(fam,t)) for k,t in enumerate(tags)]
        ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.26),ncol=3,fontsize=8.5,columnspacing=.8,handlelength=1.5)
    yield '11_first_last_ratio',f

    f=page(12,'E03   /   激活状态','零激活比例：每一层的十个实测节点',
           '每个小图是一种独立结构；每条线对应一个隐藏层。全部面板共用 0%–85% 纵轴和相同训练轮次。',
           '零激活比例 = ReLU 输出恰好为 0 的元素数 /（256 × 层宽）。它不是永久失活神经元的百分比。W128/D2 只画一次。')
    gs=grid(f,3,6,left=.087,right=.952,top=.728,bottom=.183,wspace=.28,hspace=.68)
    independent=[*[f'E03-01/W{x}' for x in WS],'E03-03/baseline',*[f'E03-02/D{x}' for x in DS if x!=2],*[f'E03-03/D{x}' for x in DS]]
    layercols=['#3B447B','#34649B','#297B9C','#208C83','#5A9163','#96823D','#B36239','#903A54']
    for i,key in enumerate(independent):
        ax=f.add_subplot(gs[i//6,i%6]);items=g[key];depth=items[0]['depth'];
        for ly in range(1,depth+1):
            rr=[r for r in items if r['layer']==ly];ax.plot([r['epoch'] for r in rr],[100*r['relu_zero_fraction'] for r in rr],color=layercols[ly-1],lw=.95,marker='.',ms=2.8)
        fam,tag=key.split('/'); name='W128 / D2' if key=='E03-01/W128' else label(fam,tag);ax.set_title(name,loc='left',size=10,weight='bold',pad=3);ax.set(xticks=[1,5,10],yticks=[0,40,80],xlim=(.8,10.2),ylim=(0,85));ax.tick_params(labelsize=8,pad=2);ax.grid(axis='y')
        if i%6:ax.tick_params(labelleft=False)
        else:ax.set_ylabel('零激活（%）',fontsize=8.8,labelpad=2)
        if i//6==2:ax.set_xlabel('Epoch',fontsize=9,labelpad=2)
    legend(f,[(f'L{i+1}',c,'.') for i,c in enumerate(layercols)],y=.097);yield '12_relu_evolution',f

    f=page(13,'E03   /   参数分量','分开看 kernel 与 bias 的梯度 RMS',
           '三种结构矩阵分列，上排权重矩阵（kernel），下排偏置（bias）。六个面板用同一正值对数色标。',
           '同一架构块内从上往下依次为各隐藏层。联合 RMS 是按各自坐标数加权的平方均值再开方，不是两项 RMS 的算术平均。')
    positive=[r[k] for r in diag for k in ('kernel_rms','bias_rms') if r[k]>0];norm2=mpl.colors.LogNorm(min(positive),max(positive));gs=grid(f,2,3,left=.112,right=.954,top=.728,bottom=.224,hspace=.49,wspace=.56)
    for j,(field,part) in enumerate([('kernel_rms','kernel'),('bias_rms','bias')]):
        for i,sp in enumerate(FAMILIES):
            ax=f.add_subplot(gs[j,i]);mat,st,mid,names=layout_rows(sp,g,field);heat(ax,mat,norm2,cmap,st,mid,names,gutter=.82);ax.tick_params(axis='y',labelsize=7.8,pad=3);ax.tick_params(axis='x',labelsize=8,pad=1);ax.set_xlabel('Epoch' if j else '',fontsize=9,labelpad=1)
            ax.set_title(f'{"ABCDEF"[j*3+i]}   {part} · {sp[2]}',loc='left',fontsize=10.6,weight='bold',pad=4)
    bar(f,norm2,cmap,[.350,.139,.31,.016],'kernel / bias 单独的梯度 RMS（共用对数色标）');yield '13_kernel_bias',f
