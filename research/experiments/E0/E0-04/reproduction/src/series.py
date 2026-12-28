from work import *
from replay import rows,one,check,sha,GRID
if not __debug__: raise RuntimeError('checks required')
def ref(p):
    return 'prep'+p+'gen'
def compare_block(group,p):
    reg={}
    for k in group:
        d=Path('runs',k);m=one(d/'metrics.csv');pol=one(d/'policy.csv')
        assert sha(d/'logits.bin')==sha(Path('runs',ref(p),'logits.bin')),('logits',k)
        if m['arm']!='A':
            key=pol['slots0']
            value=(sha(d/'slots.bin'),int(m['h2d'])+int(m['early']),m['miss'])
            assert reg.setdefault(key,value)==value,('placement',k)
        assert m['eos']=='0' and m['attempt']==m['consumed'] and m['d2d']==m['diff']=='0'
        assert (d/'decisions.bin').exists() or m['arm'] in 'AB'
        if m['arm'] not in 'AB':
            prob=(d/'decisions.bin').read_bytes()
            assert prob[2::4].count(1)==int(m['attempt'])
def setup(phase,ps):
    with worker('prep'+phase) as run:
        for p in ps:
            prepare(run,p,'prep')
            for k in [ref(p),'prep'+p+'trace']:
                assert row(k)['eos']=='0',('EOS',k)
                for f in ['ids.bin','logits.bin']:assert sha(Path('runs',k,f))==sha(Path('runs',ref(p),f))
            record('input_ok',prompt=p)
def sequence(phase,winners,start=1,suffix=''):
    batch=[r for r in sched if r['phase']==phase]
    tag=phase+suffix
    with Path('logs',tag+'-gpu.csv').open('x') as out:
        monitor=sp.Popen(['nvidia-smi','--query-gpu=timestamp,temperature.gpu,clocks.current.sm,clocks.current.memory,pcie.link.gen.current,pcie.link.width.current,memory.free,power.draw,utilization.gpu','--format=csv,nounits','-l','5'],stdout=out,creationflags=sp.CREATE_NO_WINDOW)
        try:
            with worker(tag) as run:
                for i in range(start,1+max(int(r['block'])for r in batch)):
                    group=[]
                    for r in batch:
                        if int(r['block'])!=i:continue
                        b=int(r['budget']);p=r['prompt']
                        k=r['run_id']+suffix
                        a=r['arm'] if r['arm']!='W' else winners[str(b)]
                        run(k,p,a,graph=int(a=='A'),budget=b)
                        group.append(k)
                    compare_block(group,p)
                    record('accepted',phase=phase,block=i,prompt=p,budget=b,keys=group)
        finally:
            if monitor.poll() is None:monitor.terminate()
            monitor.wait()
    record('series_ok',tag=tag)
def audit(winners):
    with worker('verify') as run:
        for p in config['pilot']['holdout']:
            for b in ([1024,768,1025,1536] if p=='V01' else [1024]):
                hashes=set()
                for a in 'ABCF'+winners[str(b)]:
                    k=f'audit_{p}_{b}_{a}'
                    run(k,p,a,graph=int(a=='A'),budget=b,kind='audit')
                    check(k)
                    d=Path('runs',k)
                    hashes.add((sha(d/'logits.bin'),sha(d/'greedy.bin')))
                    assert len(hashes)==1
                record('verified',prompt=p,budget=b)
    record('complete')
if __name__=='__main__':
    phase=sys.argv[1]
    assert sha(Path('protocol.md'))=='13f2da1c5a3c17bc9876b0654a5b8c569bf7746e02e7fa9aff07d435ff2b2893'
    events=[json.loads(l)for l in log.read_text().splitlines()]
    assert any(v['event']=='calibration_ok' for v in events)
    if phase=='S':
        setup('S',config['pilot']['screen'])
        sequence('S',{})
    elif phase=='V':
        assert any(v['event']=='series_ok' and v['tag'].startswith('S')for v in events)
        winners=json.loads(Path('selection.json').read_text())['winners']
        record('selected',winners=winners,sha=sha(Path('selection.json')))
        setup('V',config['pilot']['holdout'])
        sequence('V',winners)
        audit(winners)
