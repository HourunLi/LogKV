#!/usr/bin/env python3
"""Paired LogKV 8K smoke analysis. Python 3.8+, standard library. No model or GPU."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from collections import Counter

BASE = Path('/data/lihourun/Ulysses/out/routing_smoke')
ARMS = ('PROD','S1','S3')
lines = []
def say(s):
    lines.append(s)

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def fmt(v):
    return 'NA' if v is None else f'{v:.5g}'

def quant(values, p):
    x = sorted(v for v in values if v is not None and math.isfinite(v))
    if not x:
        return None
    i = (len(x)-1)*p
    a = int(i)
    return x[a]+(x[min(a+1,len(x)-1)]-x[a])*(i-a)

def qs(values):
    x = list(values)
    return '/'.join(fmt(quant(x,p)) for p in (.1,.5,.9))

def save(out, name, rows):
    with (out/name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read(folder, sub, prefix):
    table = {}
    for f in sorted((folder/sub).glob(prefix+'_rank*.jsonl')):
        with f.open() as src:
            for i,line in enumerate(src,1):
                if not line.strip():
                    continue
                r = json.loads(line)
                require('error' not in r, f'{f.name}:{i} collector error')
                require(int(r['rank'])==0 and r['b']==0,'Expected single rank and batch')
                k = tuple(r[t] for t in ('layer','g','seq','flush'))
                if sub=='stage2a':
                    k += (r['arm'],)
                require(k not in table, f'duplicate {sub} {k}')
                table[k]=r
    require(table, f'No records in {folder/sub}')
    return table

def load(folder, stop):
    s=json.loads((folder/'summary.json').read_text())
    name='ON' if stop else 'OFF'
    require(s['seed_stop']==stop, f'{folder} seed_stop mismatch')
    p=s.get('probe',{})
    t=s.get('triton_attach',{})
    say(f"{name} {folder.name} {s['mode']} {s['status']} exact={p.get('exact')}/{p.get('total')} mirror_diff={s.get('mirror_disagreements')} post_max={p.get('postrope_max')} Triton={t.get('confirmed','NA')} flushes={s.get('flushes')}")
    if s['status']!='PASS' or not p.get('verdict') or s.get('mirror_disagreements',0) or (s['mode']=='gpu' and not t.get('confirmed')):
        say('WARNING: verify this run before interpreting comparisons.')
    a=read(folder,'stage1','routing_diag')
    b=read(folder,'stage2a','dual_route')
    gpu=s['mode']=='gpu'
    layers=range(36 if gpu else 1)
    groups=range(8 if gpu else 2)
    selected=[0,8,16,24,32] if gpu else [0]
    fs=s['flushes']
    require(len(fs)==2 and min(fs)>=2,'Expected two sequences with multiple flushes')
    grid={(l,g,q,f) for l in layers for g in groups for q,n in enumerate(fs) for f in range(n)}
    require(set(a)==grid,f'{name} Stage1 grid mismatch: {len(grid-set(a))} missing, {len(set(a)-grid)} extra')
    require(set(b)=={k+(arm,) for k in grid if k[0] in selected for arm in ARMS},'Stage2A grid mismatch')
    for k,r in a.items():
        require(r['K_max']==24 and r['seed_stop']==stop and r['n_tokens']>0 and r['r2']>0, f'bad config {k}')
        require(r['cold_start']==(k[-1]==0),f'unexpected reset {k}')
        if k[0] in selected:
            for arm in ARMS:
                z=b[k+(arm,)]
                require(z['max_pos']==r['max_pos'] and z['n_tokens']==r['n_tokens'],f'position mismatch {k}')
                require(all(math.isfinite(z[v]) for v in ('E_post_K','E_V','eff_clusters')),f'nonfinite SSE {k}')
    return a,b,fs

def direct(rows):
    return 100*(1-sum(r['n_orphan'] for r in rows)/sum(r['n_tokens'] for r in rows))

def stats(a,keys):
    cold=[a[k] for k in keys if k[-1]==0]
    warm=[a[k] for k in keys if k[-1]>0]
    last=[a[k] for k in keys if k[:-1]+(k[-1]+1,) not in a]
    return dict(first_mean=mean(r['active_after'] for r in cold),
                first_full=sum(r['active_after']==24 for r in cold),lanes=len(cold),
                end_mean=mean(r['active_after'] for r in last),
                later_opened=sum(r['new_clusters'] for r in warm),direct_pct=direct(warm),
                **{'winner_p'+str(q)+'_median':median(r['s_winner_p'+str(q)] for r in warm) for q in (10,50,90)},
                r2=median(r['r2'] for r in warm),
                nn50=quant([r.get('nn_p50') for r in warm],.5),
                nn_zero=quant([r.get('nn_zero_frac') for r in warm],.5),
                fps24=quant([r['seed_cover'][22] for r in cold if len(r['seed_cover'])>=23],.5))

def ratio(a,b):
    return a/b if b>0 else None

def sim(b,keys):
    out={}
    for arm in ARMS:
        rows=[b[k+(arm,)] for k in keys]
        for m in ('E_post_K','E_V','tokens_total','active','eff_clusters','span_mean'):
            out[arm+'_'+m]=(sum if m in ('E_post_K','E_V','tokens_total') else mean)(r[m] for r in rows)
    for m in ('K','V'):
        suffix='E_post_K' if m=='K' else 'E_V'
        out['R2_'+m]=ratio(out['S3_'+suffix],out['S1_'+suffix])
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--off',type=Path,default=BASE/'k24_qcylfjhe')
    ap.add_argument('--on',type=Path,default=BASE/'k24_a2xyu4yz')
    ap.add_argument('--out',type=Path,default=Path('logkv_8k_analysis'))
    opt=ap.parse_args()
    out=opt.out
    out.mkdir(exist_ok=True,parents=True)
    A,B,F=load(opt.off,False)
    C,D,H=load(opt.on,True)
    require(F==H and A.keys()==C.keys() and B.keys()==D.keys(),'A/B grid mismatch')
    keys=sorted(A)
    for k in keys:
        require(all(A[k][m]==C[k][m] for m in ('n_tokens','min_pos','max_pos','r2')),f'A/B mismatch {k}')
    cold=[k for k in keys if k[-1]==0]
    layers=sorted({k[0] for k in keys})
    groups=sorted({k[1] for k in keys})
    say(f'Grid={len(layers)}L x {len(groups)}G x 2 sequences. Matched positions only, prompt identity unverified.')
    say('First active ON-OFF histogram: '+str(dict(sorted(Counter(C[k]['active_after']-A[k]['active_after'] for k in cold).items()))))
    for name,a,b in [('OFF',A,B),('ON',C,D)]:
        warm=[r for r in a.values() if not r['cold_start']]
        first=Counter()
        for l,g,q,_ in cold:
            first[next((f+1 for f in range(F[q]) if a[l,g,q,f]['active_after']==24),'never')]+=1
        v=stats(a,keys)
        say(f"{name} first_mean={v['first_mean']:.3f} full_by_flush(1-based)={dict(first)} end_mean={v['end_mean']:.3f} later_new={v['later_opened']} direct={v['direct_pct']:.6f}%")
        say('  warm median of winner d² p10/50/90='+ '/'.join(fmt(v[f'winner_p{q}_median']) for q in (10,50,90))+
            ' | winner_p50/R² p10/50/90='+qs(r['s_winner_p50']/r['r2'] for r in warm)+
            ' | NN50='+fmt(v['nn50'])+' NN_zero_frac='+fmt(v['nn_zero']))
        diff=sum(a[k]['active_after']!=r['active'] for k in a if k+('PROD',) in b for r in [b[k+('PROD',)]])
        say(f'  Stage1 active_after vs simulated PROD active mismatch={diff}/{len(b)//3}')
    say('ON first-flush FPS d² p10/50/90 across lanes (capped at K24)')
    for n in (2,8,12,16,20,24):
        x=[C[k]['seed_cover'][n-2] for k in cold if len(C[k]['seed_cover'])>=n-1]
        say(f'  seed#{n} {qs(x)} n={len(x)}')
    say('First-flush replay R² -> mean kept / full% (seed radius only, no future reassignment)')
    sweep=[]
    for r2 in (0,1,2,4,8,16,32,64,128,256,512,1024):
        kept=[int(C[k]['seeds_opened']>0)+sum(d>r2 for d in C[k]['seed_cover']) for k in cold]
        sweep.append(dict(r2=r2,mean_kept=mean(kept),full_pct=100*kept.count(24)/len(kept)))
    say(' '.join("{r2}:{mean_kept:.2f}/{full_pct:.1f}".format(**r) for r in sweep))
    save(out,'fps.csv',sweep)
    save(out,'first_active.csv',[dict(run=name,seq=q,layer=l,
         **{f'group_{g}':a[l,g,q,0]['active_after'] for g in groups})
         for name,a in [('OFF',A),('ON',C)] for q in range(len(F)) for l in layers])
    detail=[]
    for name,a in [('OFF',A),('ON',C)]:
        for l in layers:
            for g in ['all']+groups:
                detail.append(dict(run=name,layer=l,group=g,**stats(a,[k for k in keys if k[0]==l and (g=='all' or k[1]==g)])))
    save(out,'layers_groups.csv',detail)
    say('ON layer: full/lanes, meanFirst, direct%, winner50, R², NN50, FPS24 (medians)')
    for r in detail:
        if r['run']=='ON' and r['group']=='all':
            say(f"{r['layer']:02} {r['first_full']}/{r['lanes']} "+' '.join(fmt(r[k]) for k in ('first_mean','direct_pct','winner_p50_median','r2','nn50','fps24')))
    finals=sorted(k[:-1] for k in B if k[-1]=='PROD' and k[-2]==F[k[2]]-1)
    for k in finals:
        expected=sum(A[k[:3]+(f,)]['n_tokens'] for f in range(k[3]+1))
        require(all(abs(b[k+(arm,)]['tokens_total']-expected)<.5 for b in [B,D] for arm in ARMS),f'total mismatch {k}')
    say('Cluster SSE only. R2K/V=sum(S3)/sum(S1), final flush. Effective clusters PROD/S1/S3, PROD mean span.')
    sims=[]
    for name,b in [('OFF',B),('ON',D)]:
        for l in ['all']+sorted({k[0] for k in finals}):
            subset=[k for k in finals if l=='all' or k[0]==l]
            v=sim(b,subset)
            sims.append(dict(run=name,layer=l,**v))
            say(f'{name} L{l} '+' '.join(fmt(v[m]) for m in ('R2_K','R2_V','PROD_eff_clusters','S1_eff_clusters','S3_eff_clusters','PROD_span_mean')))
        say('  R2K lane p10/50/90='+qs(ratio(b[k+('S3',)]['E_post_K'],b[k+('S1',)]['E_post_K']) for k in finals))
    save(out,'cluster_sse.csv',sims)
    say('PROD pooled SSE ON/OFF K,V: '+' '.join(fmt(ratio(sum(D[k+('PROD',)][m] for k in finals),sum(B[k+('PROD',)][m] for k in finals))) for m in ('E_post_K','E_V')))
    report='\n'.join(lines)+'\n'
    (out/'report.txt').write_text(report,encoding='utf-8')
    print(report,end='')

if __name__=='__main__':
    main()
