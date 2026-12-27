from pathlib import Path
import argparse, json, time, tracemalloc, statistics, random, hashlib, platform, math
from collections import defaultdict
from simulator import make_trace
from certified_memory import monitor,contains
from verify_math import main as verify_math
P=Path(__file__).parent
C=json.loads((P/'preregistration.json').read_text())

def count_trace(cfg,seed,scenario,kind):
    anchors,rows=make_trace(cfg,seed,scenario)
    anchors2,twins=make_trace(cfg,seed,scenario,True)
    assert anchors==anchors2
    m=monitor(cfg,anchors,kind);twin=monitor(cfg,anchors,kind)
    cnt=defaultdict(float)
    for r,s in zip(rows,twins):
        assert r['context']==s['context'] and r['healthy']==s['healthy']
        z=m.step(r['t'],r['context'],r['obs']);zz=twin.step(s['t'],s['context'],s['obs'])
        f=sum(r['faults']);truth=r['healthy'];valid=f>=cfg['fault_threshold'];healthy=f<=cfg['healthy_max_fault']
        cnt['frames']+=1;cnt['unknown']+=z['decision']=='UNKNOWN'
        if healthy:
            cnt['healthy_n']+=1;cnt['fa']+=z['decision']=='FAULT';cnt['healthy_unknown']+=z['decision']=='UNKNOWN'
        if valid:
            cnt['fault_n']+=1;cnt['miss']+=z['decision']!='FAULT';cnt['fault_unknown']+=z['decision']=='UNKNOWN'
            cnt['cause_n']+=1
            true_set={i+1 for i,v in enumerate(r['faults']) if v>=cfg['cause_threshold']}
            cnt['cause_exact']+=z['decision']=='FAULT' and set(z['causes'])==true_set and bool(true_set)
            cnt['cause_wrong']+=z['decision']=='FAULT' and bool(set(z['causes'])-true_set)
            if r['obs'][1] is not None and r['obs'][2] is not None and not r['bad']:
                cnt['ass_n']+=1;cnt['ass_sum']+=abs(z['healthy_mid']-zz['healthy_mid'])/max(f,cfg['fault_threshold'])
        cnt['h_abs_error']+=abs(z['healthy_mid']-truth)/cfg['scale']
        cnt['learn']+=z['contract']
        if z['healthy_width'] is not None:
            cnt['h_width_sum']+=z['healthy_width']/cfg['scale']
            cnt['h_valid']+=bool(z['healthy_valid'])
            cnt['fault_valid']+=bool(z['fault_valid'])
            cnt['h_violation']+=bool(z['healthy_valid']) and not contains(z['healthy_set'],truth)
            cnt['fault_violation']+=bool(z['fault_valid']) and not contains(z['fault_set'],f)
            cnt['cert_frames']+=1
        cnt['components_max']=max(cnt['components_max'],z['components']);cnt['loss_max']=max(cnt['loss_max'],z['loss']);cnt['merges']+=z['merges']
        if z['decision']=='FAULT' and valid and 'first_fault_hit' not in cnt:cnt['first_fault_hit']=r['t']
    return dict(cnt)

def pooled(rows):
    s=defaultdict(float)
    for r in rows:
        for k,v in r.items():
            if k.endswith('_max'):s[k]=max(s[k],v)
            elif k!='first_fault_hit':s[k]+=v
    def rate(a,b):return s[a]/s[b] if s[b] else None
    return {'frames':int(s['frames']),'healthy_n':int(s['healthy_n']),'fault_n':int(s['fault_n']),
            'false_alarm':rate('fa','healthy_n'),'healthy_unknown':rate('healthy_unknown','healthy_n'),
            'missed_fault_time':rate('miss','fault_n'),'fault_unknown':rate('fault_unknown','fault_n'),
            'determinate':1-rate('unknown','frames'),'learning_coverage':rate('learn','frames'),
            'healthy_mae':rate('h_abs_error','frames'),'identifiable_assimilation':rate('ass_sum','ass_n'),'assimilation_n':int(s['ass_n']),
            'cause_exact':rate('cause_exact','cause_n'),'cause_wrong':rate('cause_wrong','cause_n'),
            'healthy_interval_width':rate('h_width_sum','cert_frames'),'healthy_certificate_valid_fraction':rate('h_valid','cert_frames'),
            'fault_certificate_valid_fraction':rate('fault_valid','cert_frames'),
            'healthy_containment_violations':int(s['h_violation']) if s['cert_frames'] else None,'fault_containment_violations':int(s['fault_violation']) if s['cert_frames'] else None,
            'component_count_max':int(s['components_max']),'local_gap_loss_max':int(s['loss_max']),'merges':int(s['merges'])}
def ci(rows,key):
    rng=random.Random(C['bootstrap_seed']);n=len(rows);vals=[]
    for _ in range(C['bootstrap_replicates']):
        v=pooled([rows[rng.randrange(n)] for __ in range(n)])[key]
        if v is not None:vals.append(v)
    if not vals:return None
    vals.sort();return [vals[int(0.025*(len(vals)-1))],vals[int(0.975*(len(vals)-1))]]
def perf(kind):
    anchors,trace=make_trace(C,C['development_seeds_reserved_for_validation'][0],'long_retention')
    def once():
        m=monitor(C,anchors,kind)
        for r in trace:m.step(r['t'],r['context'],r['obs'])
    times=[]
    for _ in range(3):
        t=time.perf_counter_ns();once();times.append((time.perf_counter_ns()-t)/len(trace)/1e3)
    tracemalloc.start();once();current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return {'median_microseconds_per_frame':statistics.median(times),'runs_microseconds_per_frame':times,'python_tracemalloc_peak_bytes':peak,'frames_per_run':len(trace),'note':'Measured host Python, monitor creation + steps, trace preallocated; no target board, no energy.'}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','heldout'],required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    seeds=C['held_out_seeds'] if a.split=='heldout' else C['development_seeds_reserved_for_validation']
    allrows={};summary={};all_scenarios=C['scenarios'];clean=[s for s in all_scenarios if s not in ('model_mismatch','budget_violation')]
    for kind in C['algorithms']:
        d={}
        for scen in all_scenarios:
            d[scen]=[count_trace(C,seed,scen,kind) for seed in seeds]
        allrows[kind]=d
        summary[kind]={'scenarios':{k:pooled(v) for k,v in d.items()},'nominal_envelope':pooled([r for s in clean for r in d[s]]),'all_scenarios':pooled([r for s in all_scenarios for r in d[s]])}
        # preserve seed as cluster; aggregate scenario counts per seed
        merged=[]
        for i,seed in enumerate(seeds):
            vv=defaultdict(float)
            for scen in clean:
                for k,v in d[scen][i].items():
                    if k.endswith('_max'):vv[k]=max(vv[k],v)
                    elif k!='first_fault_hit':vv[k]+=v
            merged.append(dict(vv))
        summary[kind]['nominal_cluster_ci95']={k:ci(merged,k) for k in ('false_alarm','missed_fault_time','determinate','healthy_mae','learning_coverage','identifiable_assimilation')}
        summary[kind]['gradual_ci95']=ci(d['gradual'],'missed_fault_time')
        if a.split=='heldout':summary[kind]['host_software_perf']=perf(kind)
        print(kind,json.dumps(summary[kind]['nominal_envelope'],separators=(',',':')),flush=True)
    out={'study':C['study'],'split':a.split,'seeds':seeds,'configuration_sha256':hashlib.sha256((P/'preregistration.json').read_bytes()).hexdigest(),'python':platform.python_version(),'platform':platform.platform(),'summary':summary,'per_seed_counts':allrows,'verification':verify_math(),'evidence':'Independent synthetic algebraic simulation, not industrial motor or hardware evidence. Original Closure/Zone/anchored code not executed here.'}
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
