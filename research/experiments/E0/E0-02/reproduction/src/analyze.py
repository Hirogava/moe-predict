"""Run from the lab root or from an unpacked E0-02 bundle. No model invocation."""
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
arms='ABDEF'
reruns=json.loads(Path('reruns.json').read_text()) if Path('reruns.json').exists() else {}
group=np.array([0,0,1,1,0,1,1,0,1,1,0,1,1,0,0,0])
def load(s):
    k=s['run_id']+reruns.get(s['block'],'')
    d=Path('runs')/k
    p=s['prompt_id'];arm=s['arm']
    m,=read(d/'metrics.csv')
    assert (k,arm,p,'time')==(m['run_id'],m['arm'],m['prompt_id'],m['kind'])
    assert int(m['graph'])==int(arm=='A') and float(m['share'])==0 and int(m['eos'])==0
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
        if arm in 'DEF':
            extra.update(decisions_sha=sha(d/'decisions.bin'))
            assert int(m['attempt'])+int(m['unsafe'])+int(m['no_miss'])==1920
            assert int(m['ready'])<=int(m['attempt'])==int(m['consumed'])
            assert int(m['early'])>0 and int(m['d2d'])==(0 if arm=='F' else int(m['early']))
            assert (d/'decisions.bin').stat().st_size==160*16*2*4
    r=dict(**m,block=int(s['block']),repeat=int(s['repeat']),position=int(s['position']),start=starts[k],end=ends[k],
           mean_ms=np.mean(t/1e6),p95_ms=np.quantile(t/1e6,.95,method='inverted_cdf'),**extra,
           **{x:j[x] for x in ('tag','rss','ram_min','global_gpu_delta_mib','read_bytes','page_faults')})
    blocks[r['block']][arm]=r
    groups[p,arm].append((r,t/1e6))
    return r
for s in schedule:records.append(load(s))
assert len(blocks)==48 and len({r['run_id'] for r in records})==240
def matrix(r,name,typ,shape):return np.fromfile(Path('runs',r['run_id'],name+'.bin'),dtype=typ).reshape(shape)
for b,arms_by_key in blocks.items():
    assert set(arms_by_key)==set(arms)
    assert len({x['logits_sha'] for x in arms_by_key.values()})==1
    assert len({(arms_by_key[k]['slots_sha'],arms_by_key[k]['miss'],arms_by_key[k]['bytes_host']) for k in 'BDEF'})==1
    dest=arms_by_key['F'];original=arms_by_key['D']
    assert dest['decisions_sha']==arms_by_key['E']['decisions_sha']
    slots=matrix(dest,'slots',np.uint8,(160,16,8))
    ids=matrix(dest,'ids','<i4',(160,16,8))
    dr=matrix(original,'decisions','<i4',(160,16,2))
    fr=matrix(dest,'decisions','<i4',(160,16,2))
    assert not dr[:32].any() and not dr[:,15].any()
    expected=dr.copy()
    for i,l in zip(*np.where(dr[:,:,0]>0)):
        expert,slot=dr[i,l]-1
        pos=np.flatnonzero(ids[i,l+1]==expert)
        assert len(pos)==1 and slots[i,l+1,pos[0]]==slot
        if group[l]==group[l+1] and slot in slots[i,l]:expected[i,l]=0
    assert np.array_equal(expected,fr)
    assert int(original['attempt'])-int(dest['attempt'])==int(dest['unsafe'])
    for k,data in [('D',dr),('E',fr),('F',fr)]:
        cnt=(data[:,:15,0]>0).sum(axis=0)
        assert cnt.sum()==int(arms_by_key[k]['attempt'])
        assert cnt@np.where(group[1:]==0,4079616,3538944)==int(arms_by_key[k]['early'])
write('observations.csv',records)

from statistics_e0 import calculate
fault_blocks, clean = calculate(records,groups,ps,arms,write)
hardware={}
for tag in sorted(set(r['tag'] for r in records)):
    gpu=np.loadtxt('logs/'+tag+'-gpu.csv',delimiter=',',skiprows=1,usecols=range(1,9))
    hardware[tag]={k:[float(min(v)),float(max(v))] for k,v in zip('degC smMHz memMHz gen width freeMiB powerW gpuPct'.split(),np.atleast_2d(gpu).T)}
    hardware[tag]['samples']=len(np.atleast_2d(gpu))
tags=sorted(hardware)
status=dict(accepted=len(records),active_tags=tags,blocks=len(blocks),fault_blocks=sorted(fault_blocks),
    faults=sum(r['page_faults'] for r in records),affected=sum(r['page_faults']>0 for r in records),
    sensitivity_blocks=48-len(fault_blocks),sensitivity_prompts=len(clean),hardware=hardware,
    trace_seconds=sum((dt.datetime.fromisoformat(ends[k])-dt.datetime.fromisoformat(starts[k])).total_seconds() for k in ends if k.startswith('p1N') and k.endswith('trace')),
    lengths=sorted(set(int(r['nin']) for r in records)),hashes_per_prompt={p:len({r['logits_sha'] for r in records if r['prompt_id']==p}) for p in ps})
assert all(v==1 for v in status['hashes_per_prompt'].values())
(a/'audit.json').write_text(json.dumps(status,indent=2))
diagnostics=[]
for arm in 'DEF':
    folder=Path('runs')/('s1'+arm+'diag')
    events=[x for x in read(folder/'events.csv') if int(x['next_expert'])>=0]
    costs=[sum(float(x[f'copy{i}_us']) for i in range(3)) for x in read(folder/'step33.csv') if int(x['slot'])>=0]
    diagnostics.append(dict(arm=arm,attempts=len(events),plan_us=np.median([int(x['plan_ns'])/1000 for x in events]),
        h2d_us=np.median([float(x['h2d_us']) for x in events]),step33_n=len(costs),step33_median_d2d_us=np.median(costs)))
write('diagnostics.csv',diagnostics)
print((a/'summary.csv').read_text(),(a/'effects.csv').read_text(),status)
