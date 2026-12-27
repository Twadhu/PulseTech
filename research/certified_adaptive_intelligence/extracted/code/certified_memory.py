"""Independent integer-lattice research reference, stdlib only.
All enclosures inclusive. No hardware or control API.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
from statistics import median

def union(xs):
    out=[]
    for a,b in sorted(xs):
        if a>b: continue
        if out and a<=out[-1][1]+1: out[-1]=(out[-1][0],max(b,out[-1][1]))
        else: out.append((a,b))
    return out

def intersect(xs,ys):
    out=[];i=j=0
    while i<len(xs) and j<len(ys):
        a,b=xs[i];c,d=ys[j]
        if max(a,c)<=min(b,d):out.append((max(a,c),min(b,d)))
        if b<d:i+=1
        else:j+=1
    return union(out)

def reach(xs,down,up,domain,age=1):
    return union((max(domain[0],a-down*age),min(domain[1],b+up*age)) for a,b in xs)

def hull(xs,domain):
    return (xs[0][0],xs[-1][1]) if xs else domain

def contains(xs,x):return any(a<=x<=b for a,b in xs)

def cardinality(xs):return sum(b-a+1 for a,b in xs)

def cap_components(xs,cap):
    """Fill smallest gaps; explicit local directed Hausdorff loss on grid."""
    xs=list(xs);loss=0;merges=0
    while len(xs)>cap:
        i=min(range(len(xs)-1),key=lambda j:(xs[j+1][0]-xs[j][1],j))
        a,b=xs[i];c,d=xs[i+1]
        loss=max(loss,(c-b)//2);merges+=1;xs[i:i+2]=[(a,d)]
    return xs,loss,merges

def quorum(intervals,needed,domain):
    """Integer points covered by at least needed closed intervals."""
    if needed<=0:return [domain]
    events={domain[0]:0,domain[1]+1:0}
    for a,b in intervals:
        a=max(a,domain[0]);b=min(b,domain[1])
        if a<=b:
            events[a]=events.get(a,0)+1;events[b+1]=events.get(b+1,0)-1
    n=0;out=[];ks=sorted(events)
    for i,k in enumerate(ks[:-1]):
        n+=events[k]
        if n>=needed and k<=ks[i+1]-1:out.append((k,ks[i+1]-1))
    return union(out)

@dataclass
class TrackResult:
    feasible:list
    valid:bool
    contracted:bool
    components:int
    loss:int=0
    merges:int=0

class BudgetTrack:
    """Exact per-coordinate reachable union with aligned-block outlier counter.
    A finite cap is a conservative outer approximation, not exact.
    """
    def __init__(self,prior,domain,down,up,B,K,cap=None):
        self.domain=tuple(domain); self.down=down;self.up=up;self.B=B;self.K=K;self.cap=cap
        self.levels=[list(prior)]+[[] for _ in range(K)]
        self.valid=True
    def state(self):return union(x for level in self.levels for x in level)
    def predict(self):
        if not self.valid:return [self.domain]
        return reach(self.state(),self.down,self.up,self.domain)
    def step(self,t,obs):
        if not self.valid:return TrackResult([self.domain],False,False,1)
        if t%self.B==0:
            self.levels=[self.state()]+[[] for _ in range(self.K)]
        pred=[reach(s,self.down,self.up,self.domain) for s in self.levels]
        old=union(x for s in pred for x in s)
        if obs is None:
            levels=pred
        else:
            levels=[]
            for k in range(self.K+1):
                accepted=intersect(pred[k],obs)
                skipped=pred[k-1] if k else []
                levels.append(union(accepted+skipped))
        loss=merges=0
        if self.cap:
            for k,x in enumerate(levels):
                levels[k],g,n=cap_components(x,self.cap);loss=max(loss,g);merges+=n
        self.levels=levels;u=self.state()
        if not u:
            self.valid=False;return TrackResult([self.domain],False,False,1,loss,merges)
        return TrackResult(u,True,cardinality(u)<cardinality(old),sum(map(len,levels)),loss,merges)

class QuorumTrack:
    """Block anchor + independently propagated observations; outer-only."""
    def __init__(self,prior,domain,down,up,B,K):
        self.domain=tuple(domain);self.down=down;self.up=up;self.B=B;self.K=K
        self.current=prior;self.anchor=prior;self.start=0;self.obs=[];self.valid=True
    def predict(self):
        return reach(self.current,self.down,self.up,self.domain) if self.valid else [self.domain]
    def step(self,t,obs):
        if not self.valid:return TrackResult([self.domain],False,False,1)
        pred=self.predict()
        if t%self.B==0:self.anchor=self.current;self.start=t;self.obs=[]
        if obs is not None:self.obs.append((t,obs))
        propagated=[]
        for s,v in self.obs:
            # each scalar witness is one interval or empty, not a multi-interval union
            assert len(v)<=1
            r=reach(v,self.down,self.up,self.domain,t-s)
            propagated.append(r[0] if r else (1,0))
        q=quorum(propagated,len(propagated)-self.K,self.domain)
        prior=reach(self.anchor,self.down,self.up,self.domain,t-self.start+1)
        u=intersect(prior,q)
        # A propagated previous outer set supplies a safe extra contraction.
        u=intersect(u,pred)
        if not u:self.valid=False;self.current=[];return TrackResult([self.domain],False,False,1)
        self.current=u
        return TrackResult(u,True,cardinality(u)<cardinality(pred),len(u))

def half(w,e,domain):
    """Continuous half-value interval rounded IN to integer lattice."""
    return intersect([((w-2*e+1)//2,(w+2*e)//2)],[domain])

def observations(y,hpred,E,hd,fd):
    a,b,c=y;h=None;f1=None;f2=None;total=None;td=(0,2*fd[1])
    if b is not None and c is not None:h=half(b+c,E,hd)
    if a is not None and b is not None:f1=half(a-b,E,fd)
    if a is not None and c is not None:f2=half(a-c,E,fd)
    if a is not None:
        l,u=hull(hpred,hd)
        total=intersect([(a-u-E,a-l+E)],[td])
        if h is not None:
            direct=half(2*a-b-c,2*E,td)
            total=intersect(total,direct)
    if f1 is not None and f2 is not None:
        ft=union((l1+l2,u1+u2) for l1,u1 in f1 for l2,u2 in f2)
        total=ft if total is None else intersect(total,ft)
    return h,f1,f2,total

class CertifiedMonitor:
    def __init__(self,cfg,anchors,kind):
        self.cfg=cfg;self.kind=kind;self.hd=tuple(cfg['healthy_domain']);self.fd=tuple(cfg['fault_domain'])
        B=cfg['block'];K=cfg['nominal_bad_frames_per_block'];D=cfg['healthy_drift_bound'];self.E=cfg['noise_bound'];cap=None
        Track=BudgetTrack
        if kind=='budget_cap2':cap=cfg['component_cap']
        if kind=='quorum':Track=QuorumTrack
        if kind=='budget_broad':K=cfg['broad_bad_frames_per_block'];D=cfg['broad_healthy_drift_bound'];self.E=cfg['broad_noise_bound']
        if kind=='static_wcrm_proxy':D=K=0
        def mk(pr,dom,dn,up):
            args=(pr,dom,dn,up,B,K)
            return Track(*args,cap=cap) if Track is BudgetTrack else Track(*args)
        w=cfg['healthy_prior_halfwidth']
        self.hs=[mk([(a-w,a+w)],self.hd,D,D) for a in anchors]
        dn=cfg['fault_decrease_bound'];up=cfg['fault_increase_bound']
        self.fs=[mk([(0,0)],self.fd,dn,up),mk([(0,0)],self.fd,dn,up)]
        self.total=mk([(0,0)],(0,2*self.fd[1]),2*dn,2*up)
    def step(self,t,c,y):
        hp=self.hs[c].predict()
        ho,f1,f2,fo=observations(y,hp,self.E,self.hd,self.fd)
        hs=[v.step(t,ho if i==c else None) for i,v in enumerate(self.hs)]
        fs=[self.fs[0].step(t,f1),self.fs[1].step(t,f2)]
        tr=self.total.step(t,fo)
        # Intersection with sum of marginal outer intervals remains a sound outer.
        sumf=union((a+c_,b+d) for a,b in fs[0].feasible for c_,d in fs[1].feasible)
        tf=intersect(tr.feasible,sumf)
        valid=tr.valid and all(x.valid for x in fs) and hs[c].valid and bool(tf)
        if not valid:tf=[(0,2*self.fd[1])]
        l,u=hull(tf,(0,2*self.fd[1]));tau=self.cfg['fault_threshold']
        verdict='FAULT' if valid and l>=tau else 'NORMAL' if valid and u<tau else 'UNKNOWN'
        causes=[i+1 for i,x in enumerate(fs) if valid and hull(x.feasible,self.fd)[0]>=self.cfg['cause_threshold']]
        h=hs[c];a,b=hull(h.feasible,self.hd)
        return {'decision':verdict,'healthy_mid':(a+b)/2,'healthy_width':b-a,'healthy_set':h.feasible,'healthy_valid':h.valid,
                'fault_set':tf,'fault_valid':valid,'causes':causes,'contract':h.contracted,'components':sum(x.components for x in hs+fs+[tr]),
                'loss':max(x.loss for x in hs+fs+[tr]),'merges':sum(x.merges for x in hs+fs+[tr])}

class ConventionalMonitor:
    """Matched conventional point estimators, no deterministic certificate."""
    def __init__(self,cfg,anchors,kind):
        self.cfg=cfg;self.kind=kind;self.h=list(map(float,anchors))
        self.buff=[deque(maxlen=cfg['median_window']) for a in anchors]
    def step(self,t,c,y):
        a,b,d=y;old=self.h[c]
        if b is not None and d is not None:
            w=(b+d)/2
            if self.kind=='huber':
                cl=self.cfg['huber_clip'];self.h[c]+=self.cfg['huber_gain']*max(-cl,min(cl,w-self.h[c]))
            elif self.kind=='median':
                self.buff[c].append(w);self.h[c]=float(median(self.buff[c]))
        x=self.h[c]
        # Matched physical contrast when available, otherwise reference estimate.
        f1=(a-b)/2 if a is not None and b is not None else None
        f2=(a-d)/2 if a is not None and d is not None else None
        if f1 is not None and f2 is not None:total=f1+f2
        elif a is not None:total=a-old
        else:total=None
        verdict='UNKNOWN' if total is None else 'FAULT' if total>=self.cfg['fault_threshold'] else 'NORMAL'
        causes=[i+1 for i,v in enumerate([f1,f2]) if v is not None and v>=self.cfg['cause_threshold']]
        return {'decision':verdict,'healthy_mid':x,'healthy_width':None,'healthy_set':None,'healthy_valid':None,'fault_set':None,'fault_valid':None,
                'causes':causes,'contract':abs(x-old)>1e-9,'components':0,'loss':0,'merges':0}

def monitor(cfg,anchors,kind):
    return ConventionalMonitor(cfg,anchors,kind) if kind in ('frozen','huber','median') else CertifiedMonitor(cfg,anchors,kind)
