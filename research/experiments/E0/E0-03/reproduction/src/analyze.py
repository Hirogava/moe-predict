"""Run from the lab root or from an unpacked E0-03 bundle. No model invocation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,csv,json,hashlib,datetime as dt
from collections import Counter,defaultdict
a=Path('analysis')
a.mkdir(exist_ok=True)
def read(file):
    with open(file,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(file,rows):
    with open(a/file,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
for s in Path('inputs/inputs.sha256').read_text().splitlines():
    h,n=s.split()
    assert sha(Path('inputs')/n)==h
schedule=read('inputs/schedule.csv')
assert len(schedule)==240
events=[json.loads(line) for line in Path('logs/protocol.jsonl').read_text().splitlines()]
starts={r['cmd'].split()[0]:r['time'] for r in events if r['event']=='start'}
ends={r['msg'].split()[1]:r['time'] for r in events if r['event']=='end'}
blocks=defaultdict(dict)
records=[];groups=defaultdict(list)
ps=sorted({x['prompt_id'] for x in schedule})
assert len(ps)==12
arms='ABFGH'
reruns=json.loads(Path('reruns.json').read_text()) if Path('reruns.json').exists() else {}
group=np.array([0,0,1,1,0,1,1,0,1,1,0,1,1,0,0,0])
def load(s):
    k=s['run_id']+reruns.get(s['block'],'')
    d=Path('runs')/k
    p=s['prompt_id'];arm=s['arm']
    m,=read(d/'metrics.csv')
    assert (k,arm,p,'time')==(m['run_id'],m['arm'],m['prompt_id'],m['kind'])
    assert int(m['graph'])==int(arm in 'AGH') and float(m['share'])==0 and int(m['eos'])==0
    j=json.loads((d/'manifest.json').read_text())
    res=read(d/'resources.csv')
    assert j['read_bytes']==0 and res[-1]['read_ops']==res[-2]['read_ops']
    assert j['ram_min']>=1 and j['rss']<=5*2**30 and j['global_gpu_delta_mib']<=3072
    steps=read(d/'steps.csv')
    assert [int(r['step']) for r in steps]==list(range(32,161))
    t=np.diff([int(r['ns']) for r in steps])
    assert len(t)==128 and t.min()>0 and t.sum()==int(m['elapsed_ns'])
    extra=dict(logits_sha=sha(d/'logits.bin'),route_sha='',slots_sha='',decisions_sha='',bytes_host='')
    assert (d/'logits.bin').stat().st_size==50304*4
    if arm!='A':
        assert int(m['counts'])==2560 and int(m['diff'])==0
        assert int(m['hit'])+int(m['miss'])==16384
        assert sha(d/'ids.bin')==sha(Path('routes',p+'.ids'))
        slots=np.fromfile(d/'slots.bin',dtype=np.uint8).reshape(160,16,8)
        assert slots.max()<139 and (np.diff(np.sort(slots.astype(int),axis=-1),axis=-1)>0).all()
        extra.update(slots_sha=sha(d/'slots.bin'),route_sha=sha(d/'ids.bin'),bytes_host=int(m['h2d'])+int(m['early']))
        if arm in 'FH':
            extra.update(decisions_sha=sha(d/'decisions.bin'))
            assert int(m['attempt'])+int(m['unsafe'])+int(m['no_miss'])==1920
            assert int(m['ready'])<=int(m['attempt'])==int(m['consumed'])
            assert int(m['early'])>0 and int(m['d2d'])==0
            assert (d/'decisions.bin').stat().st_size==160*16*2*4
    if arm in 'GH':assert m['ready']=='-1'
    r=dict(**m,block=int(s['block']),repeat=int(s['repeat']),position=int(s['position']),start=starts[k],end=ends[k],
           mean_ms=np.mean(t/1e6),p95_ms=np.quantile(t/1e6,.95,method='inverted_cdf'),**extra,
           **{x:j[x] for x in ('tag','rss','ram_min','global_gpu_delta_mib','read_bytes','page_faults')})
    blocks[r['block']][arm]=r
    groups[p,arm].append((r,t/1e6))
    return r
for s in schedule:records.append(load(s))
assert len(blocks)==48 and len({r['run_id'] for r in records})==240

from replay import check

replayed=[]
for b, rows in blocks.items():
    assert set(rows)==set(arms)
    assert len({v['prompt_id'] for v in rows.values()})==1
    assert len({v['logits_sha'] for v in rows.values()})==1
    for name in ['hit','miss','slots_sha','route_sha','bytes_host']:
        assert len({rows[k][name] for k in 'BFGH'})==1
    assert rows['F']['decisions_sha']==rows['H']['decisions_sha']
    stats=check(*(Path('runs',rows[k]['run_id']) for k in 'GH'))
    for k in ('miss','bytes_host','early','attempt','unsafe','no_miss'):
        assert int(rows['H'][k])==int(rows['F'][k])==stats.get(k,0)
    replayed.append(dict(block=b,prompt=rows['A']['prompt_id'],
                         **{k:stats.get(k,0) for k in ['miss','bytes_host','attempt','early','unsafe','no_miss']}))
write('replay.csv',replayed)
write('observations.csv',records)
contrasts=['HG','FB','HF','HA','FA','GB','GA']
def estimates(omit=frozenset()):
    result=[]
    for p in ps:
        line={'prompt':p}
        for arm in arms:
            xs=[(row,v) for row,v in groups[p,arm] if row['block'] not in omit]
            if not xs:break
            if not omit:assert len(xs)==4
            line[arm]=np.median([row['mean_ms'] for row,v in xs])
            line[arm+'_p95']=np.quantile(np.concatenate([v for row,v in xs]),.95,method='inverted_cdf')
        else:
            for x,y in contrasts:
                line[x+y+'_pct']=100*(1-line[x]/line[y])
                line[x+y+'_ms']=line[y]-line[x]
                line[x+y+'_tail']=100*(line[x+'_p95']/line[y+'_p95']-1)
            line['interaction_ms']=line['HG_ms']-line['FB_ms']
            result.append(line)
    return result

paired=estimates()
write('paired.csv',paired)
fault_blocks={r['block'] for r in records if r['page_faults']}
clean=estimates(fault_blocks)
summary=[]
for arm in arms:
    rr=[row for row in records if row['arm']==arm]
    t=np.mean([r[arm] for r in paired])
    s=dict(arm=arm,n=len(rr),mean_median_ms=t,rate_from_mean=1000/t,mean_p95=np.mean([r[arm+'_p95'] for r in paired]),
        ram_min=min(r['ram_min'] for r in rr),max_ws_gib=max(r['rss'] for r in rr)/2**30,
        gpu_delta_mib=max(r['global_gpu_delta_mib'] for r in rr),faults=sum(r['page_faults'] for r in rr))
    for k in ['hit','miss','bytes_host','early','d2d','attempt','ready','consumed','no_miss','unsafe']:
        s[k]='' if arm=='A' or (arm in 'GH' and k=='ready') else sum(int(r[k]) for r in rr)
    for k in ['bytes_host','early','d2d']:
        s[k+'_mib_per_step']=s[k]/len(rr)/128/2**20 if arm!='A' else ''
    summary.append(s)
write('summary.csv',summary)
idx=np.random.default_rng(20261225).integers(0,len(ps),(10000,len(ps)))
def effect(key):
    v=np.array([r[key] for r in paired])
    lo,hi=np.percentile(v[idx].mean(axis=1),[2.5,97.5])
    return dict(metric=key,mean=v.mean(),low=lo,high=hi,positive=int(sum(v>0)),
                minimum=v.min(),maximum=v.max(),sensitivity=np.mean([r[key] for r in clean]) if clean else '')
effects=[effect('interaction_ms')]
for c in contrasts:
    effects.extend(effect(c+'_'+metric) for metric in ('ms','pct','tail'))
write('effects.csv',effects)
by_key={v['metric']:v for v in effects}
choose_h=bool(by_key['HF_pct']['low']>0 and by_key['HA_pct']['mean']>0 and
              max(by_key[c+'_tail']['mean'] for c in ('HF','HA'))<=5)
brows=[]
for b,rows in blocks.items():
    one=dict(block=b,prompt=rows['A']['prompt_id'],repeat=rows['A']['repeat'],
             order=''.join(sorted(rows,key=lambda a:rows[a]['position'])),fault=int(b in fault_blocks))
    one.update({k:rows[k]['mean_ms'] for k in arms})
    one.update({c+'_ms':one[c[1]]-one[c[0]] for c in contrasts})
    one['interaction_ms']=one['HG_ms']-one['FB_ms']
    brows.append(one)
write('blocks.csv',brows)
hardware={}
for tag in sorted(set(r['tag'] for r in records)):
    gpu=np.loadtxt('logs/'+tag+'-gpu.csv',delimiter=',',skiprows=1,usecols=range(1,9))
    hardware[tag]={k:[float(min(v)),float(max(v))] for k,v in zip('degC smMHz memMHz gen width freeMiB powerW gpuPct'.split(),np.atleast_2d(gpu).T)}
    hardware[tag]['samples']=len(np.atleast_2d(gpu))
tags=sorted(hardware)
status=dict(choose_H_if_correct=choose_h,accepted=len(records),active_tags=tags,blocks=len(blocks),fault_blocks=sorted(fault_blocks),
    faults=sum(r['page_faults'] for r in records),affected=sum(r['page_faults']>0 for r in records),
    sensitivity_blocks=48-len(fault_blocks),sensitivity_prompts=len(clean),hardware=hardware,
    trace_seconds=sum((dt.datetime.fromisoformat(ends[k])-dt.datetime.fromisoformat(starts[k])).total_seconds() for k in ends if k.startswith('p1P') and k.endswith('trace')),
    lengths=sorted(set(int(r['nin']) for r in records)),hashes_per_prompt={p:len({r['logits_sha'] for r in records if r['prompt_id']==p}) for p in ps})
assert all(v==1 for v in status['hashes_per_prompt'].values())
(a/'audit.json').write_text(json.dumps(status,indent=2))
from diagnostics import generate
generate(write)
print('Independent replay complete',len(replayed))
print((a/'summary.csv').read_text())
print((a/'effects.csv').read_text())
print(status)
rounds=[]
for i in range(1,5):
    rows=[row for row in brows if row['repeat']==i]
    assert len(rows)==12 and len({row['prompt'] for row in rows})==12
    item=dict(round=i,blocks=len(rows),positive_interaction=sum(row['interaction_ms']>0 for row in rows),
              interaction_ms=np.mean([row['interaction_ms'] for row in rows]))
    for c in ('HF','HA','FA','HG','FB'):
        item[c+'_pct']=np.mean([100*(1-row[c[0]]/row[c[1]]) for row in rows])
        item[c+'_wins']=sum(row[c+'_ms']>0 for row in rows)
    rounds.append(item)
write('rounds.csv',rounds)
