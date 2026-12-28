"""Independent check of raw times, estimates, selection, decisions and complete validation runs."""
from pathlib import Path
from statistics import median,mean
import csv,math,sys,struct,json,hashlib
from collections import defaultdict
assert __debug__
def sha(f):
    with open(f,'rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(f):
    with open(f,encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
def close(a,b):
    assert math.isclose(a,float(b),abs_tol=1e-10,rel_tol=1e-10),(a,b)
def verify(tag):
    name='analysis/'+tag+'_'
    rr=read(name+'observations.csv')
    observed={r['run_id']:r for r in rr}
    events=[json.loads(l)for l in Path('logs/protocol.jsonl').read_text().splitlines()]
    starts=[r['cmd'].split() for r in events if r['event']=='start' and r['cmd'].split()[0] in observed]
    order=[s for s in read('inputs/schedule.csv')if s['phase']==tag]
    assert len(order)==len(starts)==len(rr)==len(observed)
    samples=defaultdict(list)
    for (key,p,arm,share,graph,kind,b),s in zip(starts,order):
        assert key.startswith(s['run_id']) and (p,b,kind)==(s['prompt'],s['budget'],'time')
        v=observed[key]
        assert arm==v['arm'] and s['arm']==v['role']
        ns=[int(x['ns'])for x in read(Path('runs',key,'steps.csv'))]
        steps=[(end-beg)/1e6 for beg,end in zip(ns,ns[1:])]
        assert len(steps)==128
        close((ns[-1]-ns[0])/128e6,v['mean_ms'])
        samples[b,p,s['arm']].append((s['block'],int(v['page_faults']),steps))
    faults={block for runs in samples.values()for block,pf,steps in runs if pf}
    def estimate(exclude=False):
        result={}
        for key,v in samples.items():
            runs=[s for b,pf,s in v if not exclude or b not in faults]
            if runs:
                values=sorted(y for ss in runs for y in ss)
                result[key]=median(mean(s) for s in runs),values[math.ceil(.95*len(values))-1]
        return result
    full=estimate();clean=estimate(True)
    for row in read(name+'paired.csv'):
        for (b,p,arm),(ms,p95) in full.items():
            if b==row['budget']and p==row['prompt']:close(ms,row[arm]);close(p95,row[arm+'_p95'])
    lookup={}
    for row in read(name+'effects.csv'):
        b,x,y=row['budget'],row['test'],row['base']
        pp=sorted({p for budget,p,a in full if budget==b})
        gain=lambda data:100*(1-mean(data[b,p,x][0]/data[b,p,y][0]for p in pp if (b,p,x)in data))
        v=gain(full)
        tail=100*(mean(full[b,p,x][1]/full[b,p,y][1] for p in pp)-1)
        close(v,row['gain']);close(tail,row['p95_growth'])
        close(mean(full[b,p,y][0]-full[b,p,x][0] for p in pp),row['saved_ms'])
        assert sum(full[b,p,x][0]<full[b,p,y][0]for p in pp)==int(row['wins'])
        assert int(row['remaining'])==sum((b,p,x)in clean for p in pp)
        if int(row['remaining']):close(gain(clean),row['sensitivity'])
        lookup[b,x+y]=(v,tail)
    choices=json.loads(Path('selection.json').read_text())['winners']
    if tag=='S':
        for b,w in choices.items():
            pool=[x for x in 'JDK' if max(lookup[b,x+'A'][1],lookup[b,x+'F'][1])<=5]
            assert w==max(pool or 'JDK',key=lambda a:lookup[b,a+'F'][0])
    else:
        for v in rr:
            if v['role']=='W':assert v['arm']==choices[v['budget']]
    print(tag,len(rr),'runs',len(rr)*128,'steps',len(lookup),'comparisons checked')
def hashes(full):
    f=Path('validation.csv')
    prior={}if full else{r['key']:r for r in read(f)}
    records=[]
    groups=defaultdict(set)
    for d in sorted(Path('runs').iterdir()):
        if not (d/'greedy.bin').exists():continue
        row,=read(d/'metrics.csv')
        p=row['prompt_id']
        assert row['kind']=='audit' and row['eos']=='0'
        gen='c1S01gen' if p=='S01'else 'prep'+p+'gen'
        gold=Path('runs',gen,'logits.bin').read_bytes()
        last=struct.unpack('<50304f',gold)
        sequence=Path('routes',p+'.bin').read_bytes()[4:]+struct.pack('<i',max(range(len(last)),key=last.__getitem__))
        assert sequence==(d/'greedy.bin').read_bytes() and len(sequence)==640
        if full:
            t=d/'logits.bin'
            assert t.stat().st_size==160*50304*4
            with t.open('rb') as fp:
                fp.seek(-len(gold),2);assert fp.read()==gold
            digest=sha(t)
        else:digest=prior[d.name]['logits_sha']
        greedy=sha(d/'greedy.bin')
        groups[p].add((digest,greedy))
        records.append(dict(key=d.name,prompt=p,arm=row['arm'],logits_sha=digest,greedy_sha=greedy))
    assert len(records)==73 and len(groups)==7 and all(len(g)==1 for g in groups.values())
    if full:
        with f.open('w',encoding='utf8',newline='')as fp:
            wr=csv.DictWriter(fp,fieldnames=list(records[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(records)
    else:assert records==read(f)
    print(len(records),'audits matched, full tensors read:',full)
if __name__=='__main__':
    verify('S')
    if '--screen' not in sys.argv:
        verify('V')
        hashes('--full' in sys.argv)
