"""Independent check from the observed slot owners. Does not call the engine."""
import csv,struct,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path('runs')
GROUP=[0,0,1,1,0,1,1,0,1,1,0,1,1,0,0,0]
SIZES=[4079616,3538944]
GRID=dict(F=(1,1),J=(1,2),D=(2,1),K=(2,2))
def rows(f):
    with open(f,encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def one(f):
    v,=rows(f)
    return v
def sha(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def check(k, record=None, trace=None):
    d=ROOT/k
    m=one(d/'metrics.csv') if record is None else record
    a=m['arm']
    p={n:int(v) for n,v in one(d/'policy.csv').items()} if record is None else {n:int(m[n]) for n in 'budget reserve depth width slots0 slots1 peak mid'.split()}
    def raw(key):return (d/(key+'.bin')).read_bytes() if trace is None else trace[key]
    assert m['eos']=='0' and int(m['graph'])==int(a=='A') and float(m['share'])==0,k
    expected=0 if a in 'AB' else 4
    cap=int((p['budget']-expected)//7.265625)-1
    assert p['reserve']==expected
    h,width=GRID.get(a,(0,0))
    assert (p['depth'],p['width'])==(h,width)
    if a=='A':return {}
    assert p['slots0']==p['slots1']==cap,(k,cap)
    assert m['counts']=='2560' and m['diff']==m['d2d']=='0'
    ids=list(struct.iter_unpack('<8i',raw('ids')))
    slots=list(struct.iter_unpack('8B',raw('slots')))
    assert len(ids)==len(slots)==2560
    if trace is None:assert raw('ids')==Path('routes',m['prompt_id']+'.ids').read_bytes()
    probes=raw('decisions') if h else None
    predicted=bytearray(20480)
    banks=[[None]*cap for _ in range(2)]
    t=Counter()
    for i,(choice,sl) in enumerate(zip(ids,slots)):
        step,l=divmod(i,16)
        assert len(set(choice))==len(set(sl))==8 and min(choice)>=0 and max(choice)<64 and max(sl)<cap
        bank=banks[GROUP[l]]
        if i==512:assert all(None not in arr for arr in banks),('warmup',k)
        if step>=32:
            misses=[(v,u)for v,u in zip(choice,sl) if bank[u]!=(l,v)]
            t['miss']+=len(misses)
            t['bytes']+=len(misses)*SIZES[GROUP[l]]
            if h and l>=h:
                if not misses:t['no_miss']+=1
                for rank,(v,u) in enumerate(misses[:width]):
                    off=i*8+rank*4
                    early=GROUP[l-h]==GROUP[l] and u in slots[i-h]
                    mid=h==2 and GROUP[l-1]==GROUP[l] and u in slots[i-1]
                    status=2 if early else 3 if mid else 1
                    ready=probes[off+3]
                    assert ready in (0,1) and (status==1 or not ready)
                    struct.pack_into('4B',predicted,off,v,u,status,ready)
                    if status==1:
                        t['attempt']+=1
                        t['early']+=SIZES[GROUP[l]]
                        t['ready']+=ready
                    else:
                        t['unsafe']+=1
                        if status==3:t['mid']+=1
        for v,u in zip(choice,sl):bank[u]=(l,v)
    if h:
        assert probes==predicted,('guard',k)
        assert p['mid']==t['mid']
        assert 0<p['peak']<=h*width
    for v in ['miss','attempt','ready','unsafe','early','no_miss']:
        assert int(m[v])==t[v],(v,k,m[v],t[v])
    assert int(m['hit'])+t['miss']==16384 and int(m['consumed'])==t['attempt']
    assert int(m['h2d'])+t['early']==t['bytes']
    return dict(t)
