"""Replay checks and paired estimates. Run from a lab or unzipped evidence directory."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,re,math
from collections import defaultdict
from replay import *
import numpy as np
assert __debug__
out=Path('analysis')
out.mkdir(exist_ok=True)
if __name__=='__main__':
    events=[json.loads(l)for l in Path('logs/protocol.jsonl').read_text().splitlines()]
    cfg=json.loads(Path('inputs/stand.json').read_text())['pilot']
    budgets=cfg['budgets']
    schedule=rows('inputs/schedule.csv')
    for line in Path('inputs/inputs.sha256').read_text().splitlines():
        h,f=line.split()
        assert sha(Path('inputs')/f)==h
    assert sha(Path('protocol.md'))=='13f2da1c5a3c17bc9876b0654a5b8c569bf7746e02e7fa9aff07d435ff2b2893'
def write(name,items):
    with open(out/name,'w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
def dump(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2),encoding='utf8',newline='\n')
def load(row,k,actual):
    d=ROOT/k
    m=one(d/'metrics.csv')
    p=m['prompt_id']
    pol=one(d/'policy.csv')
    assert (p,pol['budget'],m['arm'],m['kind'],m['run_id'])==(row['prompt'],row['budget'],actual,'time',k)
    check(k)
    steps=rows(d/'steps.csv')
    assert [int(r['step'])for r in steps]==list(range(32,161))
    ns=np.diff([int(r['ns'])for r in steps])
    assert len(ns)==128 and min(ns)>0 and sum(ns)==int(m['elapsed_ns'])
    t=ns/1e6
    logs=rows(d/'resources.csv')
    r=json.loads((d/'manifest.json').read_text())
    assert r['ram_min']>=1 and r['rss']<=5*2**30 and r['global_gpu_delta_mib']<=3072
    assert [l['stage']for l in logs]==['before','loaded','start','finish']
    assert r['read_bytes']==0 and all(logs[-1][f]==logs[-2][f] for f in ['io_read','read_ops'])
    assert int(logs[-1]['page_faults'])-int(logs[-2]['page_faults'])==r['page_faults']
    include=actual!='A'
    gold=sha(ROOT/('prep'+p+'gen')/'logits.bin')
    assert sha(d/'logits.bin')==gold==sha(ROOT/('prep'+p+'trace')/'logits.bin')
    return dict(phase=row['phase'],block=int(row['block']),repeat=int(row['repeat']),position=int(row['position']),
        role=row['arm'],**m,**pol,slots_per_pool=int((int(pol['budget'])-int(pol['reserve']))//7.265625)-1,
        host_bytes=int(m['h2d'])+int(m['early']) if include else '',
        slot_sha=sha(d/'slots.bin') if include else '',logits_sha=gold,
        mean_ms=float(np.mean(t)),p95_ms=float(np.quantile(t,.95,method='inverted_cdf')),
        **{v:r[v]for v in ['page_faults','ram_min','rss','global_gpu_delta_mib','tag']}),t

def paired(groups,prompts,arms,omit):
    result=[]
    for p in prompts:
        point=dict(prompt=p)
        for a in arms:
            xx=[(v,t)for v,t in groups[p,a] if v['block']not in omit]
            if not xx:break
            point[a]=np.median([r['mean_ms']for r,t in xx])
            point[a+'_p95']=np.quantile(np.concatenate([t for r,t in xx]),.95,method='inverted_cdf')
        else:result.append(point)
    return result
def estimates(pairs,clean,idx,x,y):
    def gain(data):return np.array([100*(1-r[x]/r[y])for r in data])
    v=gain(pairs)
    ms=np.array([r[y]-r[x]for r in pairs])
    tail=np.array([100*(r[x+'_p95']/r[y+'_p95']-1)for r in pairs])
    lo,hi=ci(v,idx);a,b=ci(ms,idx);l,h=ci(tail,idx)
    return dict(test=x,base=y,n=len(pairs),wins=int((v>0).sum()),gain=v.mean(),low=lo,high=hi,saved_ms=ms.mean(),ms_low=a,ms_high=b,
        p95_growth=tail.mean(),p95_low=l,p95_high=h,sensitivity=gain(clean).mean()if clean else '',remaining=len(clean))
def ci(v,idx):return np.percentile(v[idx].mean(axis=1),[2.5,97.5])
def describe(rr,a,code,points,b):
    def total(k):return sum(int(r[k])for r in rr)
    early=a in GRID
    hint=total('attempt')
    miss=total('miss')
    served=total('consumed')
    return dict(budget=b,arm=code,actual=a,n=len(rr),slots=rr[0]['slots_per_pool'],mean_ms=np.mean([p[code]for p in points]),
        p95_ms=np.mean([p[code+'_p95']for p in points]),faults=total('page_faults'),miss=miss if a!='A' else '',
        miss_pct=100*miss/(16384*len(rr))if a!='A' else '',mib_step=total('host_bytes')/2**20/128/len(rr)if a!='A' else '',
        d2d=total('d2d')if a!='A' else '',early_mib_step=total('early')/2**20/128/len(rr),attempt=hint,used=served,ready=total('ready'),
        ready_pct=100*total('ready')/hint if hint else '',late=hint-total('ready'),waste=hint-served,
        coverage=100*served/miss if early else '',no_miss=total('no_miss'),unsafe=total('unsafe'),mid=total('mid'),
        max_queue=max(int(r['peak'])for r in rr))
def audit_logs(obs):
    stats={}
    for tag in sorted({r['tag']for r in obs}):
        rr=[r for r in obs if r['tag']==tag]
        log=Path('logs',tag+'.log')
        logs=log.read_text(encoding='utf8',errors='replace')
        gp=np.atleast_2d(np.loadtxt('logs/'+tag+'-gpu.csv',delimiter=',',skiprows=1,usecols=range(1,9)))
        hardware={k:[float(min(v)),float(max(v))] for k,v in zip('degC smMHz memMHz gen width freeMiB powerW gpuPct'.split(),gp.T)}
        slots=re.findall(r'impl:\s+8 layers, q\w+:\s+(\d+) slots \(',logs)
        keys=re.findall(r'^E0 (\S+) time ',logs,re.M)
        assert len(slots)==len(keys)*2 and len(set(keys))==len(keys),(tag,len(slots),len(keys))
        assert logs.count('disabled by LLAMA_MOE_CACHE_WARMUP=0')==len(keys)
        n_graph=sum(r['arm']=='A' for r in rr)
        if len(keys)==len(rr):
            assert logs.count('look up and fill the cache within the graph')==2*n_graph
            assert logs.count('pinned=1')==48*(len(rr)-n_graph)
        assert 'warmup: populated' not in logs
        for r in rr:
            i=keys.index(r['run_id'])
            assert list(map(int,slots[2*i:2*i+2]))==[r['slots_per_pool']]*2
        stats[tag]=dict(hardware=hardware,samples=len(gp),sha=sha(log),accepted=len(rr),observed=len(keys))
    return stats


def phase(tag,choice=None):
    seen=[v for v in events if v['event']=='accepted' and v['phase']==tag]
    screen=tag=='S'
    inputs=cfg['screen' if screen else 'holdout']
    arms='ABCFJDK' if screen else 'ABCFW'
    assert len(seen)==2*len(inputs)*len(budgets)
    wanted=[v for v in schedule if v['phase']==tag]
    records=[]
    effects=[]
    summaries=[]
    pairs_out=[]
    factors=[]
    boundary=[]
    groups=defaultdict(list)
    for i,block in enumerate(seen,1):
        assert block['block']==i and len(block['keys'])==len(arms)
        ss=[r for r in wanted if int(r['block'])==i]
        assert sorted(v['arm']for v in ss)==sorted(arms)
        slots={}
        for k,r in zip(block['keys'],ss):
            a=r['arm'] if r['arm']!='W' else choice['winners'][r['budget']]
            assert k.startswith(r['run_id']) and block['prompt']==r['prompt'] and block['budget']==int(r['budget'])
            obs,t=load(r,k,a)
            if a!='A':
                val=(obs['slot_sha'],obs['host_bytes'],obs['miss'])
                assert slots.setdefault(obs['slots_per_pool'],val)==val
            records.append(obs)
            groups[int(obs['budget'])].append((obs,t))
    assert len({r['run_id']for r in records})==len(wanted)
    assert [r['run_id']for r in records]==[v['cmd'].split()[0] for v in events if v['event']=='start' and v['cmd'].split()[0] in {r['run_id']for r in records}]
    meta=dict(processes=audit_logs(records),min_ram=min(r['ram_min']for r in records),max_ws=max(r['rss']for r in records)/2**30,
        max_gpu_delta=max(r['global_gpu_delta_mib']for r in records),accepted=len(records),blocks=len(seen),steps=128*len(records),faults={})
    for b in budgets:
        rr=groups[b]
        current=defaultdict(list)
        for r,t in rr:current[r['prompt_id'],r['role']].append((r,t))
        for p in inputs:
            for a in arms:
                (r1,_),(r2,_)=current[p,a]
                assert r1['position']+r2['position']==len(arms)+1
        omit={r['block']for r,t in rr if r['page_faults']}
        points=paired(current,inputs,arms,set())
        clean=paired(current,inputs,arms,omit)
        meta['faults'][str(b)]=dict(omit=sorted(omit),remaining_blocks=len(inputs)*2-len(omit),remaining_prompts=len(clean))
        pairs_out.extend(dict(budget=b,**r)for r in points)
        idx=np.random.default_rng(20261227).integers(0,len(points),(10000,len(points)))
        for a in arms:
            sub=[v for v,t in rr if v['role']==a]
            summaries.append(describe(sub,sub[0]['arm'],a,points,b))
        contrasts=['CB','BA','CA','FA','FB','FC']
        if screen:
            contrasts+=['JA','JB','JC','JF','DA','DB','DC','DF','KA','KB','KC','KF','KD','KJ']
            cross=np.array([(r['D']-r['K'])-(r['F']-r['J'])for r in points])
            lo,hi=ci(cross,idx)
            factors.append(dict(budget=b,interaction_ms=cross.mean(),low=lo,high=hi))
        else:contrasts+=['WA','WB','WC','WF']
        for c in contrasts:
            effects.append(dict(budget=b,**estimates(points,clean,idx,*c)))
    for a in ('ABCFJDK' if screen else 'ABCF'):
        tmp=[]
        for p in inputs:
            x,y=[next(r for r in pairs_out if r['prompt']==p and r['budget']==b) for b in [1024,1025]]
            tmp.append(dict(old=x[a],old_p95=x[a+'_p95'],new=y[a],new_p95=y[a+'_p95']))
        boundary.append(dict(arm=a,**estimates(tmp,[],idx,'new','old')))
    for name,lst in [('observations',records),('summary',summaries),('paired',pairs_out),('effects',effects),('boundary',boundary),('interaction',factors)]:
        if lst:write(tag+'_'+name+'.csv',lst)
    dump(tag+'_audit.json',meta)
    print(tag,'checked',len(records),'runs',flush=True)
    return {(r['budget'],r['test']+r['base']):r for r in effects}
def choose(stats):
    output=dict(winners={},eligible={},scores={})
    for b in budgets:
        ok=[a for a in 'JDK' if all(stats[b,a+control]['p95_growth']<=5 for control in 'FA')]
        scores={a:float(stats[b,a+'F']['gain']) for a in 'JDK'}
        output['winners'][str(b)]=max(ok or 'JDK',key=scores.get)
        output['eligible'][str(b)]=ok
        output['scores'][str(b)]=scores
    return output
def decide(data,choice):
    result=[]
    for b in budgets:
        def passes(a,tests):
            return all(data[b,a+y][key]>0 for y,key in tests) and all(data[b,a+y]['p95_growth']<=5 for y in ('AF' if a=='W' else 'A'))
        f=passes('F',[('A','low'),('B','gain'),('C','gain')])
        w=passes('W',[('F','low'),('A','low'),('B','gain'),('C','gain')])
        code=choice['winners'][str(b)]
        result.append(dict(budget=b,W=code,F_pass=f,W_pass=w,carry=code if w else 'F' if f else 'none'))
    write('decision.csv',result)
if __name__=='__main__':
    mode=sys.argv[1]
    sel=choose(phase('S'))
    if mode=='select':
        assert not any(e['event']=='selected' for e in events)
        with Path('selection.json').open('x')as fp:json.dump(sel,fp,indent=2)
        print(sel)
    elif mode=='all':
        assert sel==json.loads(Path('selection.json').read_text())
        e,=[v for v in events if v['event']=='selected']
        assert e['sha']==sha(Path('selection.json')) and e['time']<min(v['time'] for v in events if v['event']=='start' and v['cmd'].startswith('prepV'))
        decide(phase('V',sel),sel)
    else:raise ValueError(mode)
