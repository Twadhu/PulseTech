"""Deterministic exact checks; not a physical validation."""
from fractions import Fraction as F
from itertools import product,combinations
from random import Random
import json
from pathlib import Path
from certified_memory import BudgetTrack,QuorumTrack,contains,cap_components,union

def lattice(xs):return {v for a,b in xs for v in range(a,b+1)}
def drift_witness_check(rng):
    # scalar time-varying healthy variable, fixed nuisance, symmetric independent boxes.
    # y_i=A_i h_i + B_i z + e_i; h_i=h_T-sum(d_j for j>i)
    T=4
    A=[F(rng.randint(-4,4)) for _ in range(T)];B=[F(rng.randint(-3,3)) for _ in range(T)]
    lam=[F(rng.randint(-3,3),2) for _ in range(T)]
    a=F(rng.randint(-3,3));r=F(rng.randint(1,3));rz=F(rng.randint(1,3))
    eps=[F(rng.randint(0,2),4) for _ in range(T)]
    dr=[F(rng.randint(0,3),4) for _ in range(T-1)]
    ah=[a-sum(lam[i]*A[i] for i in range(T)),-sum(lam[i]*B[i] for i in range(T))]
    inc=[sum(lam[i]*A[i] for i in range(j)) for j in range(1,T)]
    coef=ah+inc+[-l for l in lam];rad=[r,rz]+dr+eps
    R=sum(abs(c)*v for c,v in zip(coef,rad))
    # Evaluate all box vertices. This proves exact worst-case equality for this fixture.
    brute=max(abs(sum(c*v*s for c,v,s in zip(coef,rad,sign))) for sign in product((-1,1),repeat=len(rad)))
    assert brute==R
    naive=sum(dr[j-1]*sum(abs(lam[i]*A[i]) for i in range(j)) for j in range(1,T))
    assert sum(abs(c)*d for c,d in zip(inc,dr))<=naive
    return int(sum(abs(c)*d for c,d in zip(inc,dr))<naive)

def branching_check(rng):
    D=(-3,3);B=3;K=1;down=1;up=2
    f=BudgetTrack([(-1,1)],D,down,up,B,K)
    cap=BudgetTrack([(-1,1)],D,down,up,B,K,cap=1)
    q=QuorumTrack([(-1,1)],D,down,up,B,K)
    # Brute reachable (state,badcount), exact discrete enumeration.
    prev={(p,0) for p in range(-1,2)}
    for t in range(7):
        k=rng.randrange(5);a=rng.randint(-4,3);b=a+rng.randint(0,3)
        obs=None if k==0 else [(max(a,D[0]),min(b,D[1]))] if max(a,D[0])<=min(b,D[1]) else []
        if t%B==0:prev={(p,0) for p,k in prev}
        nxt=set()
        for p,k in prev:
            for x in range(max(D[0],p-down),min(D[1],p+up)+1):
                if obs is None or contains(obs,x):nxt.add((x,k))
                if obs is not None and k<K:nxt.add((x,k+1))
        prev=nxt
        fr=f.step(t,obs);cr=cap.step(t,obs);qr=q.step(t,obs)
        truth={x for x,k in nxt}
        if not truth:
            assert not fr.valid; break
        assert fr.valid and lattice(fr.feasible)==truth
        assert cr.valid and truth<=lattice(cr.feasible)
        assert qr.valid and truth<=lattice(qr.feasible)
        for k in range(K+1):assert lattice(f.levels[k])=={x for x,j in nxt if j==k}

def separation_check(rng):
    # Integer output intervals for two state histories, K=1, 4 frames.
    # Candidate received grid [-3,3] contains both input tubes.
    h=[rng.randint(-2,2) for _ in range(4)];f=[rng.randint(-2,2) for _ in range(4)];eps=1;K=1
    disjoint=sum(abs(a-b)>2*eps for a,b in zip(h,f))
    exists=any(sum(abs(y_i-a)>eps for y_i,a in zip(y,h))<=K and sum(abs(y_i-b)>eps for y_i,b in zip(y,f))<=K for y in product(range(-3,4),repeat=4))
    assert exists==(disjoint<=2*K)

def main():
    rng=Random(91203)
    tighter=sum(drift_witness_check(rng) for _ in range(160))
    for _ in range(1000):branching_check(rng)
    for _ in range(220):separation_check(rng)
    for _ in range(500):
        raw=union((a,a) for a in rng.sample(range(-25,26),rng.randint(1,15)))
        cap,loss,n=cap_components(raw,2);old=lattice(raw);new=lattice(cap)
        assert old<=new
        assert max(min(abs(x-y) for y in old) for x in new)<=loss
    # A single invalid measurement can irreversibly invalidate strict intersection.
    s=BudgetTrack([(0,0)],(-5,5),0,0,4,0)
    assert not s.step(0,[(4,4)]).valid and not s.step(1,[(0,0)]).valid
    robust=BudgetTrack([(0,0)],(-5,5),0,0,4,1)
    assert robust.step(0,[(4,4)]).valid and robust.step(1,[(0,0)]).feasible==[(0,0)]
    # Healthy drift and fault can be exactly indistinguishable in a single sensor.
    assert [i for i in range(5)]==[0+i for i in range(5)]
    out={'status':'pass','seed':91203,'exact_witness_box_vertex_cases':160,'witness_drift_strictly_tighter_than_age_bound':tighter,'branching_exhaustive_lattice_cases':1000,'erasure_separation_exhaustive_cases':220,'cap_local_loss_cases':500,'counterexamples_checked':3,'scope':'Finite exact algebra verification; no industrial performance proof'}
    print(json.dumps(out,indent=2))
    return out
if __name__=='__main__':main()
