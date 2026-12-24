"""Paired estimates, frozen selection and integrity checks. No model invocation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
import csv, json, hashlib, sys, datetime as dt
from collections import Counter,defaultdict
from plan import reconstruct
if not __debug__: raise RuntimeError('Assertions required')
out=Path('analysis')
out.mkdir(exist_ok=True)
def read(f):
    with open(f,encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def write(name,items):
    with open(out/name,'w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
def sha(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def save(name,v):
    (out/name).write_text(json.dumps(v,indent=2),encoding='utf8',newline='\n')
for line in Path('inputs/inputs.sha256').read_text().splitlines():
    h,n=line.split()
    assert sha(Path('inputs')/n)==h
# Original study protocol SHA-256: '87c894fedd4061c895b44a0e46c1f024245c19eb2e3d4f40536164f15c38a24e'
schedule=read('inputs/schedule.csv')
mapping=json.loads(Path('reruns.json').read_text()) if Path('reruns.json').exists() else {}
def key(s):return s['run_id']+mapping.get(s['phase']+'-'+s['block'],'')
def source(arm):return arm not in 'AF'
def stamps(k):
    rows=read(Path('runs',k,'steps.csv'))
    assert [int(r['step']) for r in rows]==list(range(32,161))
    ns=np.diff([int(r['ns']) for r in rows])
    assert len(ns)==128 and ns.min()>0
    return ns
def device(f,arm,p):
    raw=np.fromfile(f/'device.bin','<i4')
    assert raw.nbytes==471128
    ids=raw[:20480].reshape(160,16,8)
    d=raw[20480:112640].reshape(160,16,36)
    assert (raw[112640:112656]==160).all() and not raw[112656]
    assert not d[:,:,22:].any()
    assert not d[:32,:,17:22].any()
    assert d[:,:,:8].tobytes()==(f/'ids.bin').read_bytes()
    assert d[:,:,8:16].astype('u1').tobytes()==(f/'slots.bin').read_bytes()
    assert not d[:,15,17:20].any()
    if arm=='G':
        assert not ids.any() and not d[:,:,17:22].any()
    else:
        assert np.array_equal(ids,d[:,:,:8])
        assert d[:,:,17:19].tobytes()==(f/'decisions.bin').read_bytes()
        if arm=='P':assert not d[:,:,20].any()
        else:assert np.array_equal(d[:,1:,20],(d[:,:15,17]>0))
    plan=raw[112657:112657+5120]
    if arm=='Q':assert plan.tobytes()==Path('routes',p+'.plan').read_bytes()
    else:assert not plan.any()
    return d

def load(s,winner):
    k=key(s);f=Path('runs',k)
    p=s['prompt_id'];arm=s['arm'].replace('W',winner)
    m,=read(f/'metrics.csv')
    assert (k,arm,p,'time')==(m['run_id'],m['arm'],m['prompt_id'],m['kind'])
    assert int(m['graph'])==int(arm!='F') and int(m['eos'])==0 and float(m['share'])==0
    assert (f/'logits.bin').stat().st_size==50304*4
    ns=stamps(k)
    assert ns.sum()==int(m['elapsed_ns'])
    t=ns/1e6
    j=json.loads((f/'manifest.json').read_text())
    res=read(f/'resources.csv')
    assert j['read_bytes']==0 and res[-1]['read_ops']==res[-2]['read_ops']
    assert j['ram_min']>=1 and j['rss']<=5*2**30 and j['global_gpu_delta_mib']<=3072
    extra=dict(logits_sha=sha(f/'logits.bin'),route_sha='',slots_sha='',decisions_sha='',bytes_host='')
    if arm!='A':
        assert int(m['counts'])==2560 and int(m['diff'])==0 and m['d2d']=='0'
        assert int(m['hit'])+int(m['miss'])==16384
        assert sha(f/'ids.bin')==sha(Path('routes',p+'.ids'))
        extra.update(slots_sha=sha(f/'slots.bin'),route_sha=sha(f/'ids.bin'),bytes_host=int(m['h2d'])+int(m['early']))
        if source(arm):
            d=device(f,arm,p)
            assert m['ready']=='-1'
            assert d[32:,:,16].sum()==int(m['miss'])
            if arm!='G':
                assert (d[32:,:,19]==2).sum()==int(m['unsafe'])
                assert (d[32:,:,19]==1).sum()==int(m['no_miss'])
        if arm!='G':
            extra.update(decisions_sha=sha(f/'decisions.bin'))
            assert int(m['attempt'])+int(m['unsafe'])+int(m['no_miss'])==1920
        if arm in 'PG':assert m['consumed']==m['early']=='0'
        else:assert m['attempt']==m['consumed'] and int(m['early'])>0
    record=dict(phase=s['phase'],block=int(s['block']),repeat=int(s['repeat']),position=int(s['position']),
        **m,mean_ms=t.mean(),p95_ms=np.quantile(t,.95,method='inverted_cdf'),**extra,
        **{v:j[v] for v in ('tag','rss','ram_min','global_gpu_delta_mib','read_bytes','page_faults')})
    return record,t

def paired(groups,ps,arms,omit):
    result=[]
    for p in ps:
        item=dict(prompt=p)
        for arm in arms:
            xs=[(r,t) for r,t in groups[p,arm] if r['block'] not in omit]
            if not xs:break
            item[arm]=np.median([r['mean_ms'] for r,t in xs])
            item[arm+'_p95']=np.quantile(np.concatenate([t for r,t in xs]),.95,method='inverted_cdf')
        else:result.append(item)
    return result

def estimate(pairs,clean,c,idx):
    x,y=c
    def gain(rr):return np.array([100*(1-r[x]/r[y]) for r in rr])
    g=gain(pairs)
    ms=np.array([r[y]-r[x] for r in pairs])
    tail=np.array([100*(r[x+'_p95']/r[y+'_p95']-1) for r in pairs])
    def ci(arr):return np.percentile(arr[idx].mean(axis=1),[2.5,97.5])
    lo,hi=ci(g);l,h=ci(tail);ml,mh=ci(ms)
    return dict(test=x,base=y,wins=int(sum(g>0)),n=len(g),gain=g.mean(),low=lo,high=hi,
                saved_ms=ms.mean(),ms_low=ml,ms_high=mh,p95_growth=tail.mean(),p95_low=l,p95_high=h,
                sensitivity=gain(clean).mean() if clean else '',remaining=len(clean))

def phase(name,winner=''):
    entries=[s for s in schedule if s['phase']==name]
    ps=sorted({s['prompt_id'] for s in entries})
    arms=sorted({s['arm'].replace('W',winner) for s in entries})
    assert len(ps)==(12 if name.startswith('T6') else 8)
    repeats=4 if name.startswith('T6') else 2
    assert len(entries)==len(ps)*repeats*len(arms)
    assert len({key(s) for s in entries})==len(entries)
    blocks=defaultdict(dict);groups=defaultdict(list);records=[]
    for s in entries:
        r,t=load(s,winner)
        blocks[r['block']][r['arm']]=r
        groups[r['prompt_id'],r['arm']].append((r,t))
        records.append(r)
    assert all(len(groups[p,k])==repeats for p in ps for k in arms)
    assert len(blocks)==len(ps)*repeats
    replay=[]
    for b,by in blocks.items():
        assert sorted(by)==arms
        assert len({r['prompt_id'] for r in by.values()})==1
        assert len({r['logits_sha'] for r in by.values()})==1
        for key_name in ['miss','hit','route_sha','slots_sha','bytes_host']:
            assert len({r[key_name] for k,r in by.items() if k!='A'})==1
        f=by['F']
        pre,stat=reconstruct(Path('runs',f['run_id']))
        if name=='T2':assert pre==Path('routes',f['prompt_id']+'.plan').read_bytes()
        assert stat['miss']==int(f['miss']) and stat['bytes']==f['bytes_host']
        for k,r in by.items():
            if k in 'AG':continue
            assert r['decisions_sha']==f['decisions_sha']
            for v in ['attempt','no_miss','unsafe']:assert int(r[v])==stat[v]
            if k!='P':assert stat['early']==int(r['early'])
        replay.append(dict(block=b,prompt=f['prompt_id'],**{v:stat[v] for v in ['miss','bytes','early','attempt','no_miss','unsafe']}))
    faults={r['block'] for r in records if r['page_faults']}
    pairs=paired(groups,ps,arms,set())
    clean=paired(groups,ps,arms,faults)
    contrasts={'T2':['QH','QF','HF'],'T134':['PG','HP','HG','KH','LH','KF','LF','HF'],
               'T5':['YH','YF','HF'],'T6':[winner+'F',winner+'H',winner+'A','HF','HA','FA'],
               'T6Y':['YH','YF','HF']}[name]
    idx=np.random.default_rng(20261226).integers(0,len(ps),(10000,len(ps)))
    effects={c:estimate(pairs,clean,c,idx) for c in contrasts}
    summaries=[]
    for k in arms:
        rr=[r for r in records if r['arm']==k]
        info=dict(arm=k,n=len(rr),mean_ms=np.mean([p[k] for p in pairs]),p95_ms=np.mean([p[k+'_p95'] for p in pairs]),
                  min_ram=min(r['ram_min'] for r in rr),max_ws_gib=max(r['rss'] for r in rr)/2**30,
                  max_gpu_delta_mib=max(r['global_gpu_delta_mib'] for r in rr),faults=sum(r['page_faults'] for r in rr))
        for key_name in ['hit','miss','bytes_host','early','attempt','consumed','no_miss','unsafe','d2d']:
            info[key_name]=sum(int(r[key_name]) for r in rr) if k!='A' else ''
        summaries.append(info)
    for k,data in [('observations',records),('replay',replay),('paired',pairs),('summary',summaries),('effects',list(effects.values()))]:
        write(name+'_'+k+'.csv',data)
    for tag in sorted(set(r['tag'] for r in records)):
        path=Path('logs',tag+'.log')
        logs=path.read_text(encoding='utf8',errors='replace')
        assert 'E31 capture_disabled='+str(int(name in ('T5','T6Y'))) in logs
        assert logs.count('disabled by LLAMA_MOE_CACHE_WARMUP=0')==logs.count('139 slots (')//2
        assert not logs.count('populated 278/278')
        scoped=[r for r in records if r['tag']==tag]
        gr=sum(r['arm']!='F' for r in scoped)
        assert logs.count('look up and fill the cache within the graph')>=2*gr
        assert logs.count('pinned=1')>=48*(len(scoped)-gr)
        if not mapping:
            assert logs.count('disabled by LLAMA_MOE_CACHE_WARMUP=0')==len(scoped)
            assert logs.count('look up and fill the cache within the graph')==2*gr
        gpu=np.atleast_2d(np.loadtxt('logs/'+tag+'-gpu.csv',delimiter=',',skiprows=1,usecols=range(1,9)))
        hardware={k:[float(min(v)),float(max(v))] for k,v in zip('degC smMHz memMHz gen width freeMiB powerW gpuPct'.split(),gpu.T)}
        save(tag+'_audit.json',dict(accepted=len(scoped),blocks=len(blocks),fault_blocks=sorted(faults),
             remaining_blocks=len(blocks)-len(faults),remaining_prompts=len(clean),samples=len(gpu),
             hardware=hardware,log_hash=sha(path),graph_runs=gr,graphs_disabled=name in ('T5','T6Y')))
    print(name,len(records),'verified',[(k,round(v['gain'],3)) for k,v in effects.items()],flush=True)
    return effects

def select():
    phase('T2')
    mod=phase('T134')
    y=phase('T5')
    return dict(winner='K' if mod['KH']['gain']>=mod['LH']['gain'] else 'L',
                hybrid=bool(y['YH']['gain']>0 and y['YF']['gain']>0),
                **{k:float(v['gain']) for k,v in [('KH',mod['KH']),('LH',mod['LH']),('YH',y['YH']),('YF',y['YF'])]})

if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ['T2','T134','T5']:phase(mode)
    elif mode=='select':
        s=select()
        with Path('selection.json').open('x') as f:json.dump(s,f,indent=2)
        print(s)
    elif mode=='all':
        chosen=json.loads(Path('selection.json').read_text())
        assert select()==chosen
        phase('T6',chosen['winner'])
        if chosen['hybrid']:phase('T6Y')
    else:raise ValueError(mode)
