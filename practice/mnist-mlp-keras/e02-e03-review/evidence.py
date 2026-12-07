"""Read-only evidence reconciliation for the frozen December 7 Track A run (no ML runtime)."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE, ROOT = HERE.parent, HERE.parents[2]
POOL = BASE/'runs/e02_e03_track_a'
SESSION = POOL/'sessions/selection_x4xrv82t'
ORIGINAL = POOL/'reports/figures_acdetfor'
GN = BASE/'assets/2026-12-03-e02-gn01'
GN_RAW = GN/'measure_0txzj593'
GN_VIZ = GN/'analysis_0txzj593_viz01'
LAB = BASE/'e02-e03-track-a'
BS = (16,32,64,128,256,512,1024)
DS = (1,2,3,4,6,8)
WS = (32,64,128,256,512)
FLOOR = 1e-12                 # Absolute reporting threshold in gradient-RMS units.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def rel(p):
    return p.relative_to(ROOT).as_posix()


def js(file):
    return json.loads(file.read_text(encoding='utf-8'))


def csv_in(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def numeric(row):
    def number(x):
        try: return int(x)
        except ValueError: return float(x)
    return {k:number(v) for k,v in row.items()}


def csv_out(p, data):
    data = list(data)
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows(data)


def json_out(p, data):
    with p.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')


def snapshot(entries):
    folders = [ORIGINAL,SESSION,GN] + [POOL/'cases'/d for d in sorted({e['case_directory'] for e in entries})]
    files = [p for d in folders for p in d.rglob('*') if p.is_file()]
    files += [LAB/n for n in ('config.py','records.py','run.py','train.py','plots.py','settings.py')]
    files += [ROOT/'experiments/mnist-mlp-keras/e01/results/environment.json']
    return {rel(p):sha(p) for p in sorted(files)}


def check_seal(d, snap):
    manifest=js(d/'integrity.json')
    require((d/'COMPLETE').read_text().strip()==snap[rel(d/'integrity.json')],f'Broken seal: {d.name}')
    require(all(snap[rel(d/k)]==v for k,v in manifest.items()),f'Changed sealed file: {d.name}')
    require(set(p.name for p in d.iterdir() if p.is_file())==set(manifest)|{'integrity.json','COMPLETE'},f'Unexpected files: {d.name}')


def spec(label):
    family, ident = label.split('/')
    hidden=[128,64]; target=None; bs=[[1,128]]; lr=[[1,.001]]
    if family in ('E02-01','E02-02','E02-03A'):
        b=int(ident.split('B')[1]); require(b in BS,label);bs=[[1,b]]
        target=4220 if family=='E02-02' else None
        if ident.startswith('scaled-'): lr=[[1,.001*b/128]]
    elif family=='E02-03B':
        require(ident in ('S01','S02','S03'),label)
        if ident=='S02': lr=[[1,.001],[4,.0005],[7,.00025]]
        if ident=='S03': bs=[[1,128],[4,256],[7,512]]
    elif family=='E03-01': hidden=[int(ident[1:])]*2
    elif family=='E03-02': hidden=[128]*int(ident[1:])
    elif family=='E03-03':
        if ident!='baseline': d=int(ident[1:]); hidden=[192//d]*d
    else: raise ValueError(label)
    return dict(name=label,hidden=hidden,batches=bs,rates=lr,epochs=10,target=target,stride=422,seed=42)


def official_labels():
    return ([f'{family}/B{b}' for family in ['E02-01','E02-02'] for b in BS]+
            [f'E02-03A/{mode}-B{b}' for b in BS for mode in ('fixed','scaled')]+
            [f'E02-03B/{s}' for s in ('S01','S02','S03')]+[f'E03-01/W{w}' for w in WS]+
            [f'{f}/D{d}' for f in ('E03-02','E03-03') for d in DS]+['E03-03/baseline'])


def budget(s):
    step=0; samples=0; passes=[]; nodes=[]
    while (step<s['target'] if s['target'] else len(passes)<10):
        epoch=len(passes)+1
        b=next(v for e,v in reversed(s['batches']) if e<=epoch); lr=next(v for e,v in reversed(s['rates']) if e<=epoch)
        full=(54000+b-1)//b; steps=full if not s['target'] else min(full,s['target']-step)
        n=min(steps*b,54000)
        passes.append(dict(epoch=epoch,batch_size=b,learning_rate=lr,updates=steps,samples=n))
        if s['target']:
            for k in range((step//422+1)*422,step+steps+1,422): nodes.append((k,samples+min((k-step)*b,54000)))
        else: nodes.append((step+steps,samples+n))
        step+=steps;samples+=n
    return passes,nodes


def safe_ratio(first,last):
    if last==0: return '', 'zero'
    if last<=FLOOR: return '', 'near_zero'
    return first/last,'ok'


def provenance(entry):
    return dict(label=entry['label'],source_case=entry['source_case'],protocol_sha256=entry['protocol_sha256'],
                case_directory=entry['case_directory'],action=entry['action'])


def reconcile():
    sel=js(SESSION/'selection.json'); entries=sel['entries']; snap=snapshot(entries);check_seal(SESSION,snap)
    labels=[e['label'] for e in entries];expected=official_labels()
    require(sel['state']=='complete' and sel['dataset']=='MNIST' and sel['requested']==labels==expected,'Unexpected selection')
    require(Counter(e['action'] for e in entries)=={'trained':37,'reused':12},'Unexpected reuse count')
    selected={e['label']:e for e in entries}; orig=js(ORIGINAL/'sources.json')
    require(orig['entries']==[dict(session=SESSION.name,**e) for e in entries] and orig['dataset']=='MNIST','Original report mapping')
    require(orig['plot_sha256']==snap[rel(LAB/'plots.py')],'Original plot source differs')
    compare={f"{r['matrix']}/{r['label']}":r for r in csv_in(ORIGINAL/'comparison.csv')}
    require(list(compare)==labels and len(csv_in(ORIGINAL/'comparison.csv'))==len(labels),'Comparison labels')
    for line in (GN/'SHA256SUMS.txt').read_text().splitlines():
        digest,name=line.split('  ',1); require(snap[rel(GN/name)]==digest,'GN01 changed: '+name)
    split=js(ROOT/'experiments/mnist-mlp-keras/e01/results/environment.json')
    ids=np.random.default_rng(42).permutation(60000).astype('<i4'); train_ids=ids[:54000]
    wanted_probe=train_ids[np.random.default_rng(20261207).choice(54000,256,replace=False)]
    data=dict(dataset='MNIST',dataset_sha256=split['npz_sha256'],split_seed=42,train_ids_sha256=split['train_indices_sha256_le_i32'],
              validation_ids_sha256=split['val_indices_sha256_le_i32'],train_n=54000,validation_n=6000)
    require(hashlib.sha256(train_ids.tobytes()).hexdigest()==data['train_ids_sha256'] and
            hashlib.sha256(ids[54000:].tobytes()).hexdigest()==data['validation_ids_sha256'],'E01 ID reproduction')
    sources=defaultdict(list)
    for e in entries: sources[e['case_directory']].append(e['label'])
    require(len(sources)==37 and len({e['protocol_sha256'] for e in entries})==37,'Unique source/key count')
    cases={}; mappings=[]; diagnostics=[]; ratios=[]; finals=[]; src_hist=[]; probe_ids_hashes=set()
    for e in entries:
        label=e['label']; folder=POOL/'cases'/e['case_directory']; c=folder.name
        good_source=selected[e['source_case']]
        require(good_source['action']=='trained' and good_source['case_directory']==c and good_source['protocol_sha256']==e['protocol_sha256'] and not e['skipped_invalid_sources'],label+' source')
        s=spec(label);require(s==e['requested_config'],label+' schedule/architecture');plan,nodes=budget(s)
        if c not in cases:
            check_seal(folder,snap);cfg=js(folder/'config.json'); env=js(folder/'environment.json');model=js(folder/'model.json');res=js(folder/'result.json');p=cfg['protocol'];shape=p['hidden'];
            require(cfg['data']==data and res['dataset']=='MNIST' and res['state']=='complete' and cfg['source_case']==spec(e['source_case']),label+' data/config')
            for fname,h in dict(**env['source_sha256'],**{'settings.py':env['settings_sha256']}).items():
                require(h==snap[rel(LAB/fname)],'Source bytes: '+fname)
            ver={k:v for k,v in env.items() if k not in ('git_commit','started_utc','settings_sha256')}
            key=hashlib.sha256(json.dumps(dict(protocol=p,data=data,environment=ver),sort_keys=True,allow_nan=False).encode()).hexdigest()
            require(res['protocol_sha256']==cfg['protocol_sha256']==e['protocol_sha256']==key and c.startswith(key+'_'),label+' effective key')
            require(p['seed']==42 and (p['optimizer'],p['hidden_activation'],p['output_activation'])==('Adam','relu','softmax') and p['validation_batch_size']==512,label+' defaults')
            require(env['git_commit']==sel['git_commit']==orig['git_commit'] and env['settings_sha256']==sel['settings_sha256'],label+' revision')
            dims=[784,*shape,10];params=sum((a+1)*b for a,b in zip(dims,dims[1:]));require(params==model['trainable_parameters']==res['trainable_parameters'] and shape==res['hidden'],label+' parameters')
            dense=[layer['config'] for layer in model['keras_model']['layers'] if layer['class_name']=='Dense']
            require([u['units'] for u in dense]==[*shape,10] and [u['activation'] for u in dense]==['relu']*len(shape)+['softmax'] and model['optimizer']['class_name']=='Adam',label+' serialized architecture')
            h=[numeric(r) for r in csv_in(folder/'history.csv')]; require(len(h)==10 and [r['step'] for r in h]==p['validation_steps'],label+' nodes')
            best=min(h,key=lambda r:r['val_loss']);maxacc=max(h,key=lambda r:r['val_accuracy']);end=h[-1]
            require(res['final']==end and res['best_val_loss']==best and res['best_val_accuracy']==maxacc and res['optimizer_iterations']==end['step'],label+' observed extrema')
            require(all(h[i]['step']>h[i-1]['step'] and h[i]['processed_samples']>h[i-1]['processed_samples'] for i in range(1,len(h))),label+' order')
            for hist in h:
                require(all(np.isfinite(v) for v in hist.values()) and hist['samples_per_second']==hist['processed_samples']/hist['train_seconds'] and hist['updates_per_second']==hist['step']/hist['train_seconds'],label+' timed meters')
            for item in h:
                src_hist.append(dict(source_case=e['source_case'],case_directory=c,protocol_sha256=key,**item))
            passrows=csv_in(folder/'passes.csv');require(len(passrows)==len(p['passes']),label+' passes'); used=0
            for recorded,planned in zip(passrows,p['passes']):
                used+=planned['updates'];require(int(recorded['last_step'])==used and int(recorded['samples'])==planned['samples'] and int(recorded['batch_size'])==planned['batch_size'] and float(recorded['learning_rate'])==float(np.float32(planned['learning_rate'])),label+' observed budget')
            diag=folder/'diagnostics.csv';has=diag.is_file();require((p['probe_size']>0)==has,label+' diagnostics')
            if has:
                require(p['probe_size']==256 and p['probe_seed']==20261207,label+' probe plan')
                np.testing.assert_array_equal(np.load(folder/'probe_mnist_ids.npy',allow_pickle=False),wanted_probe);probe_ids_hashes.add(snap[rel(folder/'probe_mnist_ids.npy')]);
                rows=[numeric(r) for r in csv_in(diag)]; depth=len(shape)
                require(len(rows)==10*depth,label+' diagnostic size')
                e03=[name for name in sources[c] if name.startswith('E03-')]; require(bool(e03),label+' E03 alias'); primary=e03[0]
                meta=dict(architecture_label=primary,e03_labels=';'.join(e03),source_case=e['source_case'],protocol_sha256=key,
                          case_directory=c,architecture='x'.join(map(str,shape)),depth=depth,raw_csv=rel(diag))
                for i,r in enumerate(rows):
                    node=h[i//depth]; layer=i%depth+1; nk=dims[layer-1]*shape[layer-1];nb=shape[layer-1]
                    require(r['probe_n']==256 and (r['layer'],r['width'],r['coordinates'])==(layer,nb,nk+nb) and all(r[k]==node[k] for k in ('epoch','step','processed_samples','completed_passes','samples_in_partial_pass')),label+' diagnostic coordinates')
                    require(all(np.isfinite(r[k]) and r[k]>=0 for k in ('gradient_rms','kernel_rms','bias_rms','relu_zero_fraction')) and r['relu_zero_fraction']<=1,label+' probe values')
                    recon=np.sqrt((nk*r['kernel_rms']**2+nb*r['bias_rms']**2)/(nk+nb));np.testing.assert_allclose(recon,r['gradient_rms'],rtol=2e-14,atol=0)
                    zeros=r['relu_zero_fraction']*256*nb;require(abs(zeros-round(zeros))<1e-8,label+' zero counts')
                    diagnostics.append(dict(**meta,raw_csv_line=i+2,**r,kernel_coordinates=nk,bias_coordinates=nb,relu_zero_count=round(zeros)))
                for i,node in enumerate(h):
                    a,b=rows[i*depth],rows[(i+1)*depth-1];rt,flag=safe_ratio(a['gradient_rms'],b['gradient_rms'])
                    ratios.append(dict(**meta,epoch=node['epoch'],step=node['step'],first_rms=a['gradient_rms'],last_rms=b['gradient_rms'],
                                 first_over_last=rt,denominator_status=flag,absolute_floor=FLOOR,first_raw_line=i*depth+2,last_raw_line=(i+1)*depth+1))
            cases[c]=dict(protocol=p,history=h,best=best,acc=maxacc,final=end,params=params)
        case=cases[c];p=case['protocol'];h=case['history'];best=case['best'];end=case['final'];cmp=compare[label]
        require(s['hidden']==p['hidden'] and p['passes']==plan and nodes==[(r['step'],r['processed_samples']) for r in h],label+' effective protocol')
        require(not label.startswith('E03-') or p['probe_size']==256,label+' missing probe')
        require(cmp['source_directory']==c and cmp['source_case']==e['source_case'] and int(cmp['trainable_parameters'])==case['params'] and cmp['hidden']=='x'.join(map(str,s['hidden'])),label+' comparison provenance')
        for k in end.keys() & cmp.keys(): require(float(cmp[k])==end[k],label+' comparison: '+k)
        for k,node in [('val_loss',best),('val_accuracy',case['acc'])]:
            require(float(cmp['best_'+k])==node[k] and all(float(cmp['best_'+k+'_'+v])==node[v] for v in ('epoch','step','processed_samples')),label+' comparison extrema')
        mappings.append(dict(**provenance(e),hidden=cmp['hidden'],requested=json.dumps(s,separators=(',',':')),history_csv=rel(folder/'history.csv'),
                             diagnostics_csv=rel(folder/'diagnostics.csv') if p['probe_size'] else '',source_commit=sel['git_commit']))
        finals.append(dict(**provenance(e),architecture=cmp['hidden'],parameters=case['params'],**end,
                        best_val_loss=best['val_loss'],best_node=h.index(best)+1,best_epoch=best['epoch'],best_step=best['step'],best_processed_samples=best['processed_samples'],
                        best_node_accuracy=best['val_accuracy'],final_minus_best_loss=end['val_loss']-best['val_loss'],final_node=len(h),
                        final_minus_best_nodes=len(h)-(h.index(best)+1),final_minus_best_steps=end['step']-best['step'],final_minus_best_epoch=end['epoch']-best['epoch'],
                        final_minus_best_samples=end['processed_samples']-best['processed_samples'],final_minus_min_node_accuracy_pp=100*(end['val_accuracy']-best['val_accuracy']),
                        best_val_accuracy=case['acc']['val_accuracy'],best_accuracy_step=case['acc']['step']))
    require((len(src_hist),len(diagnostics),len(ratios),len(probe_ids_hashes))==(370,580,170,1),'Row counts or probe IDs')
    return dict(entries=entries,snapshot=snap,cases=cases,labels=selected,finals=finals,mappings=mappings,diagnostics=diagnostics,ratios=ratios,
                histories=src_hist,probe_sha=probe_ids_hashes.pop(),data=data)


def gn01():
    fit=js(GN_RAW/'figures/rmse_fit.json');summary=csv_in(GN_RAW/'summary.csv');draws=csv_in(GN_RAW/'draws.csv');comp=csv_in(GN_VIZ/'report/tables/rmse_comparison.csv')
    bs=np.array(BS);rms=[]
    for b,s,c in zip(bs,summary,comp,strict=True):
        group=[r for r in draws if int(r['batch_size'])==b];require([int(r['draw']) for r in group]==list(range(1,101)),'GN01 draw IDs')
        v=np.sqrt(np.mean([float(r['abs_error'])**2 for r in group]));rms.append(v)
        np.testing.assert_allclose([float(s['abs_rmse']),float(c['measured_rmse'])],v,rtol=1e-14);require(int(s['batch_size'])==int(c['batch_size'])==b,'GN01 group')
    x=np.log(bs);y=np.log(rms);b=np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2);a=y.mean()-b*x.mean()
    np.testing.assert_allclose((a,b),(fit['intercept'],fit['slope']),rtol=1e-13)
    pred=a+b*x;return dict(**fit,recalculated_slope=float(b),recalculated_intercept=float(a),log_space_r_squared=float(1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)),
                           reference_epoch=5,groups=7,draws=700),comp
