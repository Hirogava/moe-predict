"""Independent verification from the raw step endpoints. Python standard library only."""
import csv, json, math, sys, hashlib
from pathlib import Path
from statistics import median,mean
from collections import defaultdict

def read(f):
    with open(f,encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))

def digest(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()

def close(x,y):
    assert math.isclose(x,float(y),rel_tol=1e-10,abs_tol=1e-10),(x,y)

def verify(phase,w):
    out=Path('analysis')
    entries=[r for r in read('inputs/schedule.csv') if r['phase']==phase]
    mapping=json.loads(Path('reruns.json').read_text()) if Path('reruns.json').exists() else {}
    means=defaultdict(list);intervals=defaultdict(list)
    for r in entries:
        k=r['run_id']+mapping.get(phase+'-'+r['block'],'')
        key=r['prompt_id'],r['arm'].replace('W',w)
        ns=[int(v['ns']) for v in read(Path('runs',k,'steps.csv'))]
        assert len(ns)==129
        means[key].append((ns[-1]-ns[0])/128e6)
        intervals[key].extend((v-u)/1e6 for u,v in zip(ns,ns[1:]))
    ms={k:median(v) for k,v in means.items()}
    tails={k:sorted(v)[math.ceil(len(v)*.95)-1] for k,v in intervals.items()}
    ps=sorted(set(k[0] for k in means))
    for k in {v[1] for v in means}:
        for record in read(out/(phase+'_paired.csv')):
            p=record['prompt']
            close(ms[p,k],record[k])
            close(tails[p,k],record[k+'_p95'])
    eff=read(out/(phase+'_effects.csv'))
    for r in eff:
        x,y=r['test'],r['base']
        close(100*(1-mean(ms[p,x]/ms[p,y] for p in ps)),r['gain'])
        close(mean(ms[p,y]-ms[p,x] for p in ps),r['saved_ms'])
        close(100*(mean(tails[p,x]/tails[p,y] for p in ps)-1),r['p95_growth'])
        assert sum(ms[p,x]<ms[p,y] for p in ps)==int(r['wins'])
    return len(entries),len(eff)

def validate(tag,p,arms,full):
    out=[]
    for arm in arms:
        folder=Path('runs',tag+p+arm)
        gold=Path('validation.csv')
        if not full:
            previous=next(v for v in read(gold) if v['tag']==tag and v['prompt']==p and v['arm']==arm)
        f=folder/'logits.bin'
        # Step i predicts the next token. Compare the first 159 choices to
        # the reference continuation and the last to B's final logits.
        import struct
        gen='s2S01gen' if p=='S01' else 'prepR'+p+'gen'
        ref=(Path('runs')/gen/'logits.bin').read_bytes()
        vals=struct.unpack('<50304f',ref)
        final_id=max(range(len(vals)),key=vals.__getitem__)
        gold_ids=Path('routes',p+'.bin').read_bytes()[4:]+struct.pack('<i',final_id)
        assert len(gold_ids)==640 and (folder/'greedy.bin').read_bytes()==gold_ids
        if full:
            with f.open('rb') as stream:
                stream.seek(-len(ref),2)
                assert stream.read()==ref
            assert f.stat().st_size==160*50304*4
            log=digest(f)
        else:log=previous['logits_sha']
        slots=digest(folder/'slots.bin') if arm!='A' else ''
        decisions=digest(folder/'decisions.bin') if arm not in 'AG' else ''
        out.append(dict(tag=tag,prompt=p,arm=arm,logits_sha=log,greedy_sha=digest(folder/'greedy.bin'),
                         slots_sha=slots,decisions_sha=decisions))
    for k in ['logits_sha','greedy_sha','slots_sha','decisions_sha']:
        assert len({r[k] for r in out if r[k]})==1,(tag,p,k)
    return out

if __name__=='__main__':
    assert __debug__
    full='--full' in sys.argv
    selection=json.loads(Path('selection.json').read_text())
    w=selection['winner']
    stats=[verify(name,w) for name in ['T2','T134','T5','T6']+(['T6Y'] if selection['hybrid'] else [])]
    print('Timings and comparisons',stats)
    audit=[]
    for tag,arms in [('s2','FQH'),('s134','AFGPHKL'),('hybS','FHY')]:
        audit.extend(validate(tag,'S01',arms,full))
    for i in range(1,13):
        audit.extend(validate('verify',f'R{i:02}','AFH'+w,full))
        if selection['hybrid']:audit.extend(validate('hybV',f'R{i:02}','FHY',full))
    if full:
        with open('validation.csv','w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(audit[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(audit)
    else:assert read('validation.csv')==audit
    print('Audit rows',len(audit),'full tensors read',full)
