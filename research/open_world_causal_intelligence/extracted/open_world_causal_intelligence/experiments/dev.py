"""Development check: python dev.py seeds [--rule falsify|information] [--closed] [--families a,b]"""
import argparse, json, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from seek import study
from openw import worlds_study
from openw import policy as Q, faults, evidence, scoring
CFG=json.loads((ROOT/"configs/noise.json").read_text())
ap=argparse.ArgumentParser(); ap.add_argument("seeds"); ap.add_argument("--rule",default="falsify"); ap.add_argument("--closed",action="store_true"); ap.add_argument("--families",default=""); ap.add_argument("-v",action="store_true"); ap.add_argument("--steps",type=int,default=6); ap.add_argument("--world",default="a"); ap.add_argument("--alpha",type=float,default=.05); ap.add_argument("--no-exon",action="store_true")
a=ap.parse_args(); want=set(filter(None,a.families.split(",")))
FAM=[(n,f) for n,f in enumerate(faults.KNOWN+faults.FAMILIES) if f.split!="held-out" and (not want or f.name in want)]
def job(seed):
    q,anchor,chi,world=worlds_study.commissioned(seed,CFG,a.world); eng=evidence.Engine(anchor,CFG,not a.closed); rows=[]
    for n,f in FAM:
        m,_=faults.episode(q,f,seed,n,world); d,c=Q.begin(m,anchor,CFG)
        t=time.time(); r=Q.investigate(Q.Falsify() if a.rule=="falsify" else Q.Information(),m,eng,Q.menu(),d,c,settings={**Q.SETTINGS,"max_steps":a.steps,"alpha":a.alpha,"budget":40.0 if a.steps==6 else 80.0,"exonerate":not a.no_exon})
        v=r['verdict']; rows.append(dict(seed=seed,family=f.name,score=scoring.score(v,f),kind=v['kind'],top=str(('+'.join(sorted(v['top'][0])),v['top'][1])),p=v['p'],law=v['law'],cost=r['cost'],n=len(r['trace']),t=time.time()-t,sec=r['seconds'],peak=r['peak'],
          rivals=[str(('+'.join(sorted(k[0])),k[1])) for k in v['live'] if Q.contradicts(k,v['top'])],names=[x['name'] for x in r['trace']]))
    return rows
if __name__=="__main__":
    s0,s1=map(int,a.seeds.split(":")); t=time.time()
    with Pool(4) as p: R=[r for x in p.map(job,range(s0,s1+1),chunksize=1) for r in x]
    T=defaultdict(list)
    for r in R: T[r['family']].append(r)
    for k,v in T.items(): print(f"{k:28s}{dict(Counter(r['score'] for r in v))} cost {np.mean([r['cost'] for r in v]):.1f} n {np.mean([r['n'] for r in v]):.1f}")
    C=Counter(r['score'] for r in R); print('ALL',{k:round(v/len(R),3) for k,v in C.items()},'cost',np.mean([r['cost'] for r in R]).round(2))
    print('time',round(time.time()-t), 'per episode',np.mean([r['t'] for r in R]).round(2),'max w',max(r['peak'][2] for r in R))
    if a.v:
        for r in R:
            if r['score'] not in ('exact',): print(r['seed'],r['family'],r['score'],r['kind'],r['top'],round(r['p'],2),r['law'],r['rivals'][:6],r['names'])
