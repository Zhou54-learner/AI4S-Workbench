"""Visual grammar shared with the archived GN01 scientific atlas."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
import numpy as np

INK='#1D2C35'; TEXT='#4F606B'; GRID='#DFE5E8'; FRAME='#AAB6BC'
TEAL='#177E75'; BLUE='#425991'; RUST='#AD494F'; GOLD='#AD6829'; SKY='#297FA8'; PURPLE='#705187'; OLIVE='#65752C'
PALETTE=[PURPLE,BLUE,SKY,TEAL,OLIVE,GOLD,RUST,'#41494D']; MARK=['o','s','^','D','v','P','X','h']
BUDGET=[('10 轮',TEAL,'o'),('4,220 步',PURPLE,'s')]; POLICIES=[('固定 LR',BLUE,'o'),('线性缩放',GOLD,'D')]


def configure():
    fonts=set(font_manager.get_font_names()); font=next((x for x in ('DengXian','Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC') if x in fonts),None)
    if not font: raise ValueError('A Simplified Chinese font is needed')
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':[font,'DejaVu Sans'],'font.size':10,'pdf.fonttype':42,
        'path.simplify':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':FRAME,'axes.linewidth':.7,
        'axes.labelcolor':INK,'text.color':INK,'axes.titlecolor':INK,'xtick.color':TEXT,'ytick.color':TEXT,'xtick.labelsize':9,
        'ytick.labelsize':9,'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.65,'ytick.major.width':.65,
        'axes.unicode_minus':False,'axes.labelsize':10,'axes.labelpad':5,'axes.axisbelow':True,'grid.color':GRID,'grid.linewidth':.65,
        'figure.facecolor':'white','savefig.facecolor':'white','legend.frameon':False,'axes.formatter.useoffset':False})
    return font


def page(n,topic,title,sub,foot):
    f=plt.figure(figsize=(12.2,7.15));
    f.text(.061,.958,'MNIST   /   TRACK A     ·     '+topic,weight='bold',size=9.5,color=TEXT)
    f.text(.946,.958,f'图 {n:02d}   /   13',ha='right',size=9.4,color=TEXT)
    f.text(.060,.880,title,size=22.5,weight='bold'); f.text(.062,.822,sub,size=11.2,color=TEXT)
    f.add_artist(Line2D([.062,.947],[.068,.068],transform=f.transFigure,lw=.7,color=GRID))
    f.text(.062,.029,foot,size=9.2,color=TEXT)
    return f


def grid(f,rows,cols,**kwargs):
    kw=dict(left=.085,right=.946,top=.740,bottom=.168,hspace=.78,wspace=.31);kw.update(kwargs)
    return f.add_gridspec(rows,cols,**kw)


def panel(ax,title,y=None,x=None):
    ax.set_title(title,loc='left',size=12.2,weight='bold',pad=8);ax.grid(axis='y');
    if y: ax.set_ylabel(y)
    if x: ax.set_xlabel(x)


def line(ax,x,y,color,marker,label=None,ls='-',ms=4.5,**kwargs):
    return ax.plot(x,y,ls=ls,marker=marker,color=color,lw=1.5,ms=ms,label=label,**kwargs)[0]


def legend(f,styles,y=.106,cols=None,lines=None,hollow=()):
    h=[Line2D([],[],color=c,marker=m,lw=1.5,ms=5,label=t,
              ls=lines[i] if lines else '-',mfc='white' if i in hollow else c)
       for i,(t,c,m) in enumerate(styles)]
    f.legend(handles=h,loc='center',bbox_to_anchor=(.50,y),ncol=cols or len(h),columnspacing=2,handlelength=2,fontsize=9.3)


def batch_axis(ax,bs):
    ax.set_xscale('log',base=2);ax.set_xticks(bs,labels=list(map(str,bs)));ax.set_xlim(min(bs)/1.17,max(bs)*1.17);ax.xaxis.set_minor_formatter(NullFormatter());ax.set_xlabel('批大小 B')


def epochs(ax): ax.set(xticks=[1,3,5,7,10],xlim=(.7,10.3),xlabel='Epoch')


def report_table(ax,headers,rows,align=None,weights=None,highlight=(),fontsize=10.4,barcols=None):
    ax.set_axis_off(); weights=np.array(weights or [1]*len(headers)); edges=np.r_[0,np.cumsum(weights)/weights.sum()]; n=len(rows)+1
    step=.91/n
    for i,rec in enumerate([headers,*rows]):
        y=.96-(i+.5)*step; ishead=i==0
        if i-1 in highlight:
            ax.add_patch(plt.Rectangle((0,y-step/2),1,step,transform=ax.transAxes,fc='#EDF5F3',ec='none',zorder=0))
        if not ishead and barcols:
            for j,(values,color) in barcols.items():
                width=(edges[j+1]-edges[j]-.026)*values[i-1]/max(values)
                ax.add_patch(plt.Rectangle((edges[j]+.010,y-step*.26),width,step*.52,transform=ax.transAxes,
                                           fc=color,ec='none',zorder=.1))
        for j,val in enumerate(rec):
            left=(align[j]=='left') if align else j==0
            x=edges[j]+.010 if left else edges[j+1]-.015
            ax.text(x,y,str(val),ha='left' if left else 'right',va='center',transform=ax.transAxes,
                    fontsize=fontsize if not ishead else fontsize-.2,weight='bold' if ishead else 'normal',color=INK if not ishead else TEXT)
        yy=y-step/2
        ax.plot([0,1],[yy,yy],transform=ax.transAxes,color=FRAME if ishead else GRID,lw=.9 if ishead else .6)
