"""One context at a time. T2 first, selection before any held-out timings."""
from work import *
from plan import reconstruct

def digest(k,f='logits'):
    path=Path('runs',k,f+'.bin')
    with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()

def validate(keys,full=False):
    ms={a:row(k) for a,k in keys.items()}
    assert len({digest(k) for k in keys.values()})==1,keys
    if full:
        assert len({digest(k,'greedy') for k in keys.values()})==1
        assert all(Path('runs',k,'logits.bin').stat().st_size==160*50304*4 for k in keys.values())
    ref=keys['F']
    for a,k in keys.items():
        m=ms[a]
        assert int(m['eos'])==0 and int(m['graph'])==int(a not in 'BF')
        if a=='A':continue
        assert digest(k,'slots')==digest(ref,'slots'),k
        assert digest(k,'ids')==digest(ref,'ids'),k
        assert m['counts']=='2560' and m['diff']=='0' and m['d2d']=='0'
        assert (m['hit'],m['miss'])==(ms['F']['hit'],ms['F']['miss'])
        assert int(m['h2d'])+int(m['early'])==int(ms['F']['h2d'])+int(ms['F']['early'])
        if a not in 'BG':
            assert digest(k,'decisions')==digest(ref,'decisions'),k
            assert all(m[col]==ms['F'][col] for col in ['attempt','unsafe','no_miss'])
            assert int(m['attempt'])+int(m['unsafe'])+int(m['no_miss'])==1920
        if a in 'BGP':
            assert m['early']==m['consumed']=='0'
        else:
            assert int(m['early'])==int(ms['F']['early'])>0 and m['attempt']==m['consumed']
    record('verified' if full else 'block_ok',key=ref,arms=''.join(keys),count=ms['F']['attempt'])

def init(run,p,tag,plan):
    prepare(run,p,tag)
    gen,trace=tag+p+'gen',tag+p+'trace'
    assert row(gen)['eos']=='0' and digest(gen,'ids')==digest(trace,'ids') and digest(gen)==digest(trace)
    if plan:
        k=tag+p+'offline'
        run(k,p,'F',kind='offline')
        assert digest(k)==digest(gen)
        table,st=reconstruct(Path('runs',k))
        with Path('routes',p+'.plan').open('xb') as f:f.write(table)
        record('oracle',prompt=p,sha=hashlib.sha256(table).hexdigest(),**st)

def audit(run,p,tag,arms):
    keys={}
    for a in arms:
        k=tag+p+a
        run(k,p,a,graph=int(a not in 'BF'),kind='audit')
        keys[a]=k
    validate(keys,True)

def smoke(tag,arms,first):
    with worker(tag) as run:
        if first:init(run,'S01',tag,True)
        audit(run,'S01',tag,arms)
        for a in arms:
            if a in 'AQB' and a!='Q':continue
            k=tag+'diag'+a
            run(k,'S01',a,graph=int(a!='F'),kind='diag')
            assert digest(k)==digest('s2S01gen')
            assert digest(k,'slots')==digest(tag+'S01F','slots')
            if a!='G':assert digest(k,'decisions')==digest(tag+'S01F','decisions')
    record('smoke_ok',tag=tag)

def series(phase,winner='',start=1,suffix=''):
    batch=[r for r in sched if r['phase']==phase]
    tag=phase+suffix
    with Path('logs',tag+'-gpu.csv').open('x') as out:
        telemetry=sp.Popen(['nvidia-smi','--query-gpu=timestamp,temperature.gpu,clocks.current.sm,clocks.current.memory,pcie.link.gen.current,pcie.link.width.current,memory.free,power.draw,utilization.gpu','--format=csv,nounits','-l','5'],stdout=out,creationflags=sp.CREATE_NO_WINDOW)
        try:
            with worker(tag) as run:
                for block in range(start,1+max(int(r['block']) for r in batch)):
                    keys={}
                    for r in batch:
                        if int(r['block'])!=block:continue
                        a=winner if r['arm']=='W' else r['arm']
                        k=r['run_id']+suffix
                        keys[a]=k
                        run(k,r['prompt_id'],a,graph=int(a!='F'))
                    validate(keys)
        finally:
            if telemetry.poll() is None:telemetry.terminate()
            telemetry.wait()
    record('series_ok',tag=tag)

def setup(tag,phase):
    with worker(tag) as run:
        for p in sorted({r['prompt_id'] for r in sched if r['phase']==phase}):
            init(run,p,tag,phase=='T2')
    record('inputs_ok',tag=tag)

def screen():
    smoke('s2','FQH',True)
    setup('prepS','T2')
    series('T2')

def rest():
    smoke('s134','AFGPHKL',False)
    series('T134')
    smoke('hybS','FHY',False)
    series('T5')

def final():
    selection=json.loads(Path('selection.json').read_text())
    w=selection['winner']
    assert w in 'KL'
    record('selected',**selection)
    setup('prepR','T6')
    series('T6',w)
    if selection['hybrid']:series('T6Y')
    with worker('verify') as run:
        for i in range(1,13):audit(run,f'R{i:02}','verify','AFH'+w)
    if selection['hybrid']:
        with worker('hybV') as run:
            for i in range(1,13):audit(run,f'R{i:02}','hybV','FHY')
    record('all_confirmed')

if __name__=='__main__':
    dict(screen=screen,rest=rest,final=final)[sys.argv[1]]()
