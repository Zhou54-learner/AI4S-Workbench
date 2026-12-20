"""Rebuild the four-page vector atlas from the archived CSVs. No MNIST or training imports."""
import argparse
import csv
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

W, H = 1120, 780
INK, BODY, MUTED = '#152F43', '#314F63', '#52697A'
TEAL, RUST, PURPLE = '#00796F', '#C24D24', '#6056AE'
GRID, AXIS, LIGHT = '#D3DFE4', '#8299A4', '#F1F6F7'
CASES = [('D2-relu','D2  ReLU'), ('D8-relu','D8  ReLU'), ('D2-sigmoid','D2  Sigmoid'), ('D8-sigmoid','D8  Sigmoid')]
SEEDS = [(42, TEAL, 'circle'), (43, RUST, 'square'), (44, PURPLE, 'diamond')]
STEPS = list(range(1,9)) + [422*i + 1 for i in range(1,10)]


def text(x, y, s, size=12, color=BODY, bold=False, anchor='left'):
    font = 'Bold' if bold else 'Body'
    s = str(s)
    width = pdfmetrics.stringWidth(s, font, size)
    x -= {'left':0, 'center':.5, 'right':1}[anchor]*width
    if x < 0 or x+width > W or y-size < 0 or y+3 > H:
        raise ValueError('Text outside page: '+s)
    missing = [c for c in s if ord(c) not in pdfmetrics.getFont(font).face.charWidths]
    if missing:
        raise ValueError(f'Font lacks {missing}')
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font, size)
    pdf.drawString(x, H-y, s)


def line(x, y, x2, y2, color=GRID, width=.7):
    pdf.setLineWidth(width)
    pdf.setStrokeColor(HexColor(color))
    pdf.line(x, H-y, x2, H-y2)


def rect(x, y, w, h, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, H-y-h, w, h, stroke=0, fill=1)


def point(x, y, color, shape, r=3):
    pdf.setFillColor(HexColor(color))
    if shape == 'circle':
        pdf.circle(x, H-y, r, stroke=0, fill=1)
    elif shape == 'square':
        rect(x-r, y-r, 2*r, 2*r, color)
    else:
        pdf.saveState()
        pdf.translate(x,H-y)
        pdf.rotate(45)
        pdf.rect(-r,-r,2*r,2*r,stroke=0,fill=1)
        pdf.restoreState()


def legend(x, y, label, color, shape):
    point(x, y-4, color, shape, 4)
    text(x+11, y, label, 12, color, True)


def pos(value, lo, hi, a, b):
    if not lo <= value <= hi:
        raise ValueError(f'Out of axis range: {value} not in [{lo}, {hi}]')
    return a + (value-lo)/(hi-lo)*(b-a)


def header(page, label, question, description):
    pdf.bookmarkPage(str(page))
    pdf.addOutlineEntry(label, str(page))
    rect(44,27,5,14,TEAL)
    text(59,39,'MNIST MLP    /    E05     从梯度到参数更新',12,TEAL,True)
    text(1076,39,f'{label}      /      0{page}   —   04',12,MUTED,True,'right')
    text(44,83,question,25,INK,True)
    text(45,112,description,13)
    line(44,133,1076,133,AXIS)


def footer(source, reference):
    line(44,722,1076,722,AXIS)
    text(44,749,'数据  /  '+source,10.8,MUTED)
    text(1076,749,'联读  /  '+reference,10.8,MUTED,False,'right')
    pdf.showPage()


def horizontal_grid(x, width, y, end, limits, ticks, bottom=False):
    for val, label in ticks:
        xc = pos(val,*limits,x,x+width)
        zero = val == 0 and limits[0] < 0
        line(xc,y,xc,end,AXIS if zero else GRID,1.1 if zero else .65)
        text(xc,end+18 if bottom else y-10,label,10.3,MUTED,False,'center')


def prescribed(rows):
    header(1,'指定梯度','第 5 步起，输入梯度相同，第二个坐标会怎样移动？',
           '二维参数从 (0, 0) 出发。第一维梯度始终为 1，第二维按下方两段历史给定。每条轨迹都从新建的优化器开始，学习率为 0.001。')
    legend(50,162,'历史 A    第 1–8 步均为 +0.1',TEAL,'circle')
    legend(355,162,'历史 B    第 1–4 步为 −0.1，第 5–8 步为 +0.1',RUST,'square')
    text(1076,162,'横轴和读数均为实测值 × 1,000',12,MUTED,False,'right')
    data = {(r['rule'],r['history'],int(r['step'])):r for r in rows}
    text(44,206,'更新规则',13,INK,True)
    text(166,206,'步号',13,INK,True,'center')
    groups = [('sgd','SGD'), ('momentum','SGD + 动量'), ('adam','Adam')]
    for i,(rule,name) in enumerate(groups):
        y = 274+148*i
        line(44,y-23,1076,y-23)
        rect(144,y+22,932,42,LIGHT)
        text(44,y+48,name,14,INK,True)
        if rule == 'momentum':
            text(44,y+69,'动量系数 0.9',11,MUTED)
        for j,t in enumerate((4,5,8)):
            text(166,y+43*j+4,t,12,INK,j==1,'center')
    for x,w,lo,hi,ticks,field,title in [
        (218,250,-1.1,1.1,[-1,-.5,0,.5,1],'delta2','单步增量   /   更新后 − 更新前'),
        (660,275,-8.5,5,[-8,-6,-4,-2,0,2,4],'displacement2','累计位移   /   更新后 − 初值')]:
        text(x,206,title,13,INK,True)
        horizontal_grid(x,w,244,680,(lo,hi),[(v,str(v).replace('-','−')) for v in ticks])
        for k,(h,color,shape) in enumerate([('A',TEAL,'circle'),('B',RUST,'square')]):
            end = x+w+64+64*k
            text(end,234,h,12,color,True,'right')
            for i,(rule,_) in enumerate(groups):
                for j,t in enumerate((4,5,8)):
                    value = float(data[rule,h,t][field])*1000
                    y = 274+148*i+43*j
                    yc = y+(-6 if k==0 else 6)
                    stop = pos(value,lo,hi,x,x+w)
                    line(pos(0,lo,hi,x,x+w),yc,stop,yc,color,3.2)
                    point(stop,yc,color,shape,3.4)
                    s = f'{value:+.3f}' if value else '0.000'
                    text(end,y+4,s.replace('-','−'),12,color,False,'right')
    line(44,680,1076,680)
    text(44,704,'第 4 步是切换前的最后一步，浅色行是第 5 步。这里没有训练模型，横轴正负只表示坐标移动的方向。',11.6)
    footer('trajectories.csv   ·   第二坐标，展示 6 条轨迹的 3 个时点','12 月 7 日第 4–5 页：学习率与调度')


def training(u):
    header(2,'训练批次','同一批图片上，首层与末隐藏层的权重梯度和更新有多大？',
           '种子 42，Adam，每个点来自 128 张训练图片的一次真实更新。D2 和 D8 每层均为 128 个单元，参数总数分别为 118,282 和 217,354。')
    legend(50,160,'首个隐藏层 L1',TEAL,'circle')
    legend(224,160,'末隐藏层 L2 或 L8',RUST,'square')
    text(1076,160,'横轴分两段：左侧是第 1–8 步，右侧是第 2–10 轮的第一步。两段之间不连线。',11.7,MUTED,False,'right')
    cols = [
        (196,'kernel_gradient_rms','权重梯度 RMS','损失 / 权重单位，对数轴',math.log10,(-8,-2),[(-8,'1e−8'),(-6,'1e−6'),(-4,'1e−4'),(-2,'1e−2')]),
        (501,'kernel_delta_rms','权重增量 RMS','权重单位，读数为实测值 × 1,000',lambda v:v*1000,(0,1),[(0,'0'),(.5,'0.5'),(1,'1.0')]),
        (806,'kernel_relative','相对更新量','增量 RMS / 更新前权重 RMS（%）',lambda v:v*100,(0,1.8),[(0,'0'),(.9,'0.9'),(1.8,'1.8')])]
    for i,(case,label) in enumerate(CASES):
        y = 237+i*104
        text(44,y+37,label,14,INK,True)
        text(45,y+57,'L1  /  L'+case[1],11.5,MUTED)
        if i > 0:
            line(44,y-14,1076,y-14,GRID,.55)
        for left,key,title,unit,scale,bounds,ticks in cols:
            w,h = 260,76
            if i == 0:
                text(left,195,title,14,INK,True)
                text(left,214,unit,11,MUTED)
            xs = [left+4+j*14+(24 if j>=8 else 0) for j in range(17)]
            rect(xs[8]-7,y,xs[-1]-xs[8]+14,h,LIGHT)
            for val,s in ticks:
                yc = pos(val,*bounds,y+h,y)
                line(left,yc,left+w,yc)
                text(left-9,yc+3.5,s,10.1,MUTED,False,'right')
            for role,color,shape,dx in [('last',RUST,'square',2.7),('first',TEAL,'circle',-2.7)]:
                ys = [pos(scale(float(u[42,case,t,role][key])),*bounds,y+h,y) for t in STEPS]
                for j in range(17):
                    if j not in (0,8):
                        line(xs[j-1]+dx,ys[j-1],xs[j]+dx,ys[j],color,1.35)
                    point(xs[j]+dx,ys[j],color,shape,2.3)
            if i == 3:
                for j,num in enumerate([*range(1,9),*range(2,11)]):
                    text(xs[j],y+h+17,num,9.3,MUTED,False,'center')
                text((xs[0]+xs[7])/2,665,'第 1 轮 · 步号',10.8,BODY,True,'center')
                text((xs[8]+xs[-1])/2,665,'轮号 · 每轮首批',10.8,BODY,True,'center')
    text(44,701,'每列共用纵轴。RMS 为均方根。同一步的两个标记左右错开。右段步号为 423、845、1,267、1,689、2,111、2,533、2,955、3,377、3,799。',11.4)
    footer('updates.csv   ·   seed = 42，kernel，17 个采样步','12 月 7 日第 11 页、12 月 12 日第 12 页：固定探针梯度')


def detail(u):
    header(3,'单步复核','只看第 5 步，权重和偏置在各层分别变了多少？',
           '种子 42，第 1 轮第 5 批，对应第 2 页左段的第 5 个采样点。每组从上到下为首个隐藏层、末隐藏层和输出层。每个点只统计对应层内的一类参数。')
    legend(50,161,'权重矩阵 kernel',TEAL,'circle')
    legend(224,161,'偏置向量 bias',RUST,'square')
    text(1076,161,'纵向错开两类标记，数值只读横轴。最右列的相对更新量只计算权重。',11.7,MUTED,False,'right')
    cols = [
        (232,247,'gradient_rms','梯度 RMS','损失 / 参数单位，对数轴',math.log10,(-8,-1),[(-8,'1e−8'),(-6,'1e−6'),(-4,'1e−4'),(-2,'1e−2'),(-1,'1e−1')]),
        (532,184,'before_rms','更新前参数 RMS','参数单位，原值',float,(0,.12),[(0,'0'),(.04,'0.04'),(.08,'0.08'),(.12,'0.12')]),
        (766,184,'delta_rms','实际增量 RMS','参数单位，实测值 × 1,000',lambda v:v*1000,(0,.8),[(0,'0'),(.2,'0.2'),(.4,'0.4'),(.6,'0.6'),(.8,'0.8')])]
    text(44,203,'配置',13,INK,True)
    text(154,203,'层',13,INK,True)
    text(1075,203,'相对更新量',13,INK,True,'right')
    text(1075,221,'kernel（%）',11,MUTED,False,'right')
    for i in range(4):
        y = 270+i*97
        if i%2:
            rect(44,y-2,1032,97,LIGHT)
        line(44,y-2,1076,y-2)
    for x,w,k,label,unit,scale,domain,ticks in cols:
        text(x,203,label,13,INK,True)
        text(x,221,unit,11,MUTED)
        horizontal_grid(x,w,263,655,domain,ticks)
    for i,(case,name) in enumerate(CASES):
        top = 285+i*97
        text(50,top+36,name,13.5,INK,True)
        for j,role in enumerate(('first','last','output')):
            y = top+j*32
            r = u[42,case,5,role]
            text(154,y+4,'输出层' if role=='output' else r['layer'],11.5,MUTED if j==2 else BODY)
            for x,w,k,_,_,scale,domain,_ in cols:
                for part,color,dy,shape in [('kernel',TEAL,-4,'circle'), ('bias',RUST,4,'square')]:
                    v = scale(float(r[part+'_'+k]))
                    point(pos(v,*domain,x,x+w),y+dy,color,shape,3.5)
            text(1068,y+4,f"{100*float(r['kernel_relative']):.4f}",12,TEAL,True,'right')
    line(44,656,1076,656)
    r = u[42,'D2-sigmoid',5,'first']
    result = 100*float(r['kernel_relative'])
    text(44,689,'复算示例',12,TEAL,True)
    text(122,689,f"D2 Sigmoid，L1 权重：增量 RMS {float(r['kernel_delta_rms']):.8f} ÷ 更新前 RMS {float(r['kernel_before_rms']):.8f} ≈ {result:.4f}%。",12)
    footer('updates.csv   ·   seed = 42，step = 5，含输出层 out','12 月 7 日第 13 页、12 月 12 日第 12–13 页：权重与偏置')


def seeds(u, history, changes, validation):
    header(4,'三种子配对','换一个训练种子，同一组对照的差值会变号吗？',
           '每个种子内，四个配置的样本顺序相同，同深度的初值相同。换种子时初值和顺序一起变化，划分与固定探针不变。这里只列本次 12 次训练。')
    text(44,167,'各配置实测值',15,INK,True)
    for i,(seed,color,shape) in enumerate(SEEDS):
        legend(753+118*i,166,'种子 '+str(seed),color,shape)
    pairs = [('D8-relu','D2-relu','D8 − D2  /  ReLU'), ('D8-sigmoid','D2-sigmoid','D8 − D2  /  Sigmoid'),
             ('D2-sigmoid','D2-relu','Sigmoid − ReLU  /  D2'), ('D8-sigmoid','D8-relu','Sigmoid − ReLU  /  D8')]
    sections = [(267,5,'L1 权重相对更新量  /  第 5 步',(-1.3,.3),[-1.2,-.8,-.4,0,.2]),
                (552,3799,'L1 权重相对更新量  /  第 3,799 步',(-.15,.12),[-.15,-.1,-.05,0,.05,.1]),
                (837,None,'验证准确率  /  第 10 轮末',(-3.2,.8),[-3,-2,-1,0,.5])]
    for i,(_,label) in enumerate(CASES):
        y = 261+i*31
        if i%2:
            rect(44,y-19,1032,31,LIGHT)
        text(50,y+1,label,12.7,INK,True)
    text(50,228,'配置',12,INK,True)
    line(44,240,1076,240)
    line(44,366,1076,366)
    text(44,405,'同种子配对差值',15,INK,True)
    text(1076,405,'以前项减后项，横轴单位为百分点。三列刻度不同，竖线标出零点。',12,MUTED,False,'right')
    for i,(_,_,label) in enumerate(pairs):
        y = 469+i*53
        text(50,y+4,label,12.4,INK,False)
        line(44,y+26,1076,y+26)
    for x,t,label,bounds,ticks in sections:
        text(x+115,202,label+'（%）',12.3,INK,True,'center')
        for k,(seed,color,shape) in enumerate(SEEDS):
            col = x+34+k*81
            text(col,228,seed,11,color,True,'center')
            for i,(case,_) in enumerate(CASES):
                val = u[seed,case,t,'first']['kernel_relative'] if t else history[seed,case]['val_accuracy']
                text(col,262+31*i,f'{100*float(val):.4f}' if t else f'{100*float(val):.3f}',12,color,False,'center')
        text(x+115,435,(f'第 {t:,} 步相对更新量差' if t else '第 10 轮验证准确率差'),12,INK,True,'center')
        horizontal_grid(x,230,443,654,bounds,[(v,str(v).replace('-','−')) for v in ticks],True)
        for i,(a,b,_) in enumerate(pairs):
            for k,(seed,color,shape) in enumerate(SEEDS):
                if t:
                    val = 100*float(changes[seed,a,b,t]['kernel_relative_diff'])
                    direct = 100*(float(u[seed,a,t,'first']['kernel_relative'])-float(u[seed,b,t,'first']['kernel_relative']))
                else:
                    val = float(validation[seed,a,b]['val_accuracy_delta_pp'])
                    direct = 100*(float(history[seed,a]['val_accuracy'])-float(history[seed,b]['val_accuracy']))
                if not math.isclose(val,direct,abs_tol=1e-12):
                    raise ValueError('Pairing error')
                point(pos(val,*bounds,x,x+230),469+i*53+(k-1)*10,color,shape,3.4)
    text(44,702,'第 3,799 步是第 10 轮首批，验证发生在第 4,220 步之后。表中数值已四舍五入，差值用未舍入值计算。三个种子只描述本次观测。',11.5)
    footer('updates.csv、history.csv、paired_updates.csv、paired_validation.csv','12 月 12 日第 5–6 页：激活与验证曲线')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New PDF path')
    parser.add_argument('--tables', type=Path, default=Path(__file__).resolve().parent/'results/tables')
    parser.add_argument('--font', default='C:/Windows/Fonts/msyh.ttc')
    parser.add_argument('--bold', default='C:/Windows/Fonts/msyhbd.ttc')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = json.loads((args.tables.parent/'verification.json').read_text(encoding='utf-8'))
    hashes = report['audited_sha256']
    # Use the sealed session's end as the reproducible source timestamp.
    os.environ['SOURCE_DATE_EPOCH'] = str(int(datetime.fromisoformat(report['finished_utc']).timestamp()))

    def read(name):
        f = args.tables/(name+'.csv')
        if hashlib.sha256(f.read_bytes()).hexdigest() != hashes['tables/'+f.name]:
            raise ValueError('Changed table: '+name)
        with f.open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))

    updates = {(int(r['seed']),r['case'],int(r['step']),r['role']):r for r in read('updates') if r['role']!='middle'}
    val = {(int(r['seed']),r['case']):r for r in read('history') if r['epoch']=='10'}
    paired = {(int(r['seed']),r['left'],r['right'],int(r['step'])):r for r in read('paired_updates') if r['role']=='first'}
    diff = {(int(r['seed']),r['left'],r['right']):r for r in read('paired_validation') if r['epoch']=='10'}
    pdfmetrics.registerFont(TTFont('Body',args.font))
    pdfmetrics.registerFont(TTFont('Bold',args.bold))
    pdf = Canvas(str(args.output), pagesize=(W,H), invariant=1, pageCompression=1)
    pdf.setTitle('E05  从梯度到参数更新')
    pdf.setAuthor('AI4S Workbench')
    pdf.setCreator('E05 / plot_atlas.py')
    pdf.setSubject('MNIST MLP | SGD, momentum, Adam | 42, 43, 44')
    prescribed(read('trajectories'))
    training(updates)
    detail(updates)
    seeds(updates,val,paired,diff)
    pdf.save()
