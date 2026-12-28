import json, os, sys, time
from pathlib import Path
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from seek import study
from openw import policy as Q, faults, evidence
CFG=json.loads((ROOT/"configs/noise.json").read_text())
seed=int(sys.argv[1])
q,anchor,chi=study.commissioned(seed,CFG); print('chi',round(chi,2))
eng=evidence.Engine(anchor,CFG); print(len(eng.labels),'labels')
want=sys.argv[2:] 
fam=[f for f in faults.KNOWN+[x for x in faults.FAMILIES if x.split=="development"] if not want or f.name in want]
for f in fam:
    n=[x.name for x in faults.KNOWN+faults.FAMILIES].index(f.name)
    m,_=faults.episode(q,f,seed,n)
    d,c=Q.begin(m,anchor,CFG)
    t=time.time(); r=Q.investigate(Q.Falsify(),m,eng,Q.menu(),d,c)
    v=r['verdict']; b=r['belief']
    print(f"{f.name:28s}{v['kind']:10s} {'+'.join(sorted(v['top'][0])) or '-'} | {v['top'][1]} p={v['p']:.2f} law={v['law']} live={[('+'.join(sorted(k[0])),k[1]) for k in v['live'] if Q.contradicts(k,v['top'])]} unver={len(v['unverified'])} cost={r['cost']:.1f} chi={b.chi2:.0f}/{b.count} t={time.time()-t:.1f} :: {[x['name'] for x in r['trace']]}")
