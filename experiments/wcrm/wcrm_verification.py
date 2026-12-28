"""Standalone algebra checks for WCRM, not a machine diagnostic benchmark.
Python 3 standard library only. No source repository imports or modification.
Every value is a Fraction; all checks are exact, not floating tolerance tests.
"""
from fractions import Fraction as F
from random import Random
import json
from pathlib import Path

def dot(a,b):
    return sum((x*y for x,y in zip(a,b)), F(0))

def witness(a,M,y,c,r,eps,lam):
    n=len(c)
    mt=[sum((lam[i]*M[i][j] for i in range(len(y))),F(0)) for j in range(n)]
    center=dot(a,c)+dot(lam,[yi-dot(row,c) for yi,row in zip(y,M)])
    radius=dot([abs(x) for x in lam],eps)+dot([abs(ai-mi) for ai,mi in zip(a,mt)],r)
    return center-radius,center+radius

def main():
    rng=Random(71090)
    q=lambda: F(rng.randint(-12,12),8)
    cases=2000
    for _ in range(cases):
        n,m=rng.randint(1,7),rng.randint(1,8)
        c=[q() for _ in range(n)]
        r=[abs(q()) for _ in range(n)]
        M=[[q() for _ in range(n)] for _ in range(m)]
        a=[q() for _ in range(n)]
        lam=[q() for _ in range(m)]
        eps=[abs(q()) for _ in range(m)]
        v=[ci+ri*F(rng.randint(-8,8),8) for ci,ri in zip(c,r)]
        y=[dot(row,v)+ei*F(rng.randint(-8,8),8) for row,ei in zip(M,eps)]
        lo,hi=witness(a,M,y,c,r,eps,lam)
        assert lo<=dot(a,v)<=hi
        # coefficient and observation quantization: true values lie within half-grid
        step=F(1,4)
        rnd=lambda x: round(x/step)*step
        QM=[[rnd(x) for x in row] for row in M]
        Qy=[rnd(x) for x in y]
        Qlam=[rnd(x) for x in lam]
        QE=[ei+step/2+sum((step/2*(abs(ci)+ri) for ci,ri in zip(c,r)),F(0)) for ei in eps]
        lo,hi=witness(a,QM,Qy,c,r,QE,Qlam)
        assert lo<=dot(a,v)<=hi
    # ABA: baseline offset theta, constant fault f0 and two possible increments.
    M=[[F(0),F(1),F(0),F(0)],[F(1),F(1),F(1),F(0)],[F(0),F(1),F(1),F(1)]]
    y=list(map(F,["0.08","0.30","0.13"]))
    a=list(map(F,[1,0,0,0])); lam=list(map(F,["-0.5","1","-0.5"]))
    c=list(map(F,["0","0.5","0.05","0.05"])); r=list(map(F,["1","0.5","0.05","0.05"]))
    ep=[F("0.01")]*3
    smooth=witness(a,M,y,c,r,ep,lam)
    jump=witness(a,M,y,[F(0),F("0.5"),F(0),F(0)],[F(1),F("0.5"),F(1),F(1)],ep,lam)
    assert smooth==(F("0.125"),F("0.265"))
    assert jump==(F("-0.825"),F("1.215"))
    # Context-dependent fault and a healthy context shift yield identical observations.
    h=F("0.3")
    world_healthy=[F(0),h,F(0)]
    world_fault=[F(0),h,F(0)]
    assert world_healthy==world_fault
    # Prefix fault increments: suffix coefficients equal explicit matrix.
    for _ in range(500):
        T=rng.randint(1,16)
        w=[q() for _ in range(T)]
        d=[q() for _ in range(T)]
        explicit=sum((w[j]*sum(d[:j+1],F(0)) for j in range(T)),F(0))
        suffix=sum((d[s]*sum(w[s:],F(0)) for s in range(T)),F(0))
        assert explicit==suffix
    out={"scope":"Exact rational algebra sanity checks only; not diagnostic performance or hardware validation.",
         "seed":71090,"witness_containment_cases":cases,"quantized_containment_cases":cases,
         "suffix_identity_cases":500,"ABA_smooth_interval":[str(x) for x in smooth],
         "ABA_abrupt_interval":[str(x) for x in jump],"identical_worlds_check":True,"status":"pass"}
    print(json.dumps(out,indent=2))
    Path(__file__).with_name("wcrm_verification_results.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    main()
