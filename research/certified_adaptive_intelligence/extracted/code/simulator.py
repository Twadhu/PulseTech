"""Independent synthetic algebraic observation model. Not a motor simulator."""
from random import Random
SCENARIOS=("healthy_drift","gradual","abrupt","cooling","nonmonotonic","context_switch","corruption","model_mismatch","long_retention","simultaneous","budget_violation")
def make_trace(cfg,seed,scenario,twin=False):
    # Independently predictable channels from seed; twin keeps all nuisance variables identical.
    rng=Random(seed*1009+SCENARIOS.index(scenario)*173)
    T=cfg['long_steps'] if scenario=='long_retention' else cfg['steps']
    h=[-1100,300,1700];anchors=[x+rng.randint(-250,250) for x in h]
    drift=[27,-31,35];f=[0,0];rows=[]
    bad={}
    for start in range(0,T,cfg['block']):
        n=2 if scenario=='budget_violation' else 1 if scenario in ('corruption','model_mismatch','simultaneous') else 0
        n=min(n,T-start)
        for t in rng.sample(range(start,min(start+cfg['block'],T)),n):bad[t]=1
    for t in range(T):
        # Natural healthy variation obeys nominal bound, except explicit mismatch world.
        for j in range(3):
            sign=1 if (t//60+j)%2==0 else -1
            delta=sign*drift[j]+rng.randint(-8,8)
            if scenario=='model_mismatch' and 55<=t<85:delta+=130
            h[j]+=delta
        c=(t//20)%3
        if scenario=='context_switch':c=(t//7+t//37)%3
        if scenario=='long_retention':c=0 if t<30 or t>=290 else 1 if t<160 else 2
        if scenario in ('gradual','corruption','model_mismatch','budget_violation','long_retention') and 30<=t<110:f[0]=min(9000,f[0]+100)
        if scenario=='abrupt' and t==65:f[0]=8500
        if scenario=='cooling' and 40<=t<140:f[1]=min(9000,f[1]+85)
        if scenario=='nonmonotonic':
            if 25<=t<85:f[0]=min(9000,f[0]+130)
            elif 85<=t<120:f[0]=max(0,f[0]-250)
            elif 140<=t<170:f[0]=min(9000,f[0]+180)
        if scenario=='simultaneous':
            if 35<=t<115:f[0]=min(8500,f[0]+110)
            if 65<=t<155:f[1]=min(9000,f[1]+95)
        ff=[0,0] if twin else list(f)
        # Matched frame-level errors, correlated missingness, corruption. No labels exposed to learners.
        e=[rng.randint(-cfg['noise_bound'],cfg['noise_bound']) for _ in range(3)]
        y=[h[c]+ff[0]+ff[1]+e[0],h[c]-ff[0]+ff[1]+e[1],h[c]+ff[0]-ff[1]+e[2]]
        if scenario=='model_mismatch':
            # unmodelled fault-dependent temperature cross-coupling bounded by broad noise in this toy.
            y[1]+=ff[0]//20;y[2]+=ff[0]//20
        if t in bad:
            j=rng.randrange(3); y[j]+=rng.choice((-1,1))*rng.randint(1800,7000)
        dropout=rng.random()
        if dropout<0.12 or scenario=='context_switch' and t%23<7:
            y[1]=y[2]=None
        elif dropout<0.20:y[rng.choice((1,2))]=None
        if rng.random()<0.018:y[0]=None
        rows.append({'t':t,'context':c,'obs':tuple(y),'healthy':h[c],'faults':tuple(ff),'bad':t in bad})
    return anchors,rows
