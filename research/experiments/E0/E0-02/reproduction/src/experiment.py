from work import *
def digest(k,f):
    return hashlib.sha256(Path('runs',k,f+'.bin').read_bytes()).hexdigest()
def validate(keys):
    assert set(keys)==set('ABDEF')
    ms={a:row(k) for a,k in keys.items()}
    for a in 'BDEF':
        assert digest(keys[a],'slots')==digest(keys['B'],'slots')
    assert len({digest(k,'logits') for k in keys.values()})==1,keys
    assert len({(ms[a]['hit'],ms[a]['miss'],int(ms[a]['h2d'])+int(ms[a]['early'])) for a in 'BDEF'})==1
    assert digest(keys['E'],'decisions')==digest(keys['F'],'decisions')
    for a in 'DEF':
        m=ms[a]
        assert int(m['early'])>0 and m['attempt']==m['consumed']
        assert (m['early']==m['d2d']) if a!='F' else (int(m['d2d'])==0)
    assert ms['E']['unsafe']==ms['F']['unsafe']
    record('block_ok',key=keys['F'],count=ms['F']['attempt'],unsafe=ms['F']['unsafe'])
def smoke(tag):
    with worker(tag) as run:
        prepare(run,'S01',tag)
        keys={}
        for a in 'ABDEF':
            keys[a]=tag+a
            run(tag+a,'S01',a,graph=int(a=='A'))
        validate(keys)
        for kind in ['audit','check']:
            for a in ['B','B2','D','E','F','A']:
                k=tag+a+kind
                run(k,'S01',a[0],graph=int(a=='A'),kind=kind)
                if a!='B':
                    assert all(v[0]==0 for v in compare(k,tag+'B'+kind).values())
        for a in 'DEF':
            run(tag+a+'diag','S01',a,kind='diag')
            assert compare(tag+a+'diag',tag+'B')['logits'][0]==0
            assert digest(tag+a+'diag','slots')==digest(tag+'B','slots')
    record('smoke_ok',tag=tag)
def prep(tag):
    with worker(tag) as run:
        for i in range(1,13):
            p=f'N{i:02}'
            prepare(run,p,tag)
            assert row(tag+p+'gen')['eos']=='0'
            assert digest(tag+p+'gen','ids')==digest(tag+p+'trace','ids')
            assert digest(tag+p+'gen','logits')==digest(tag+p+'trace','logits')
    record('prep_ok',tag=tag)
def pilot(tag):
    assert any(json.loads(x)['event']=='smoke_ok' for x in log.read_text().splitlines())
    assert any(json.loads(x)['event']=='prep_ok' for x in log.read_text().splitlines())
    with worker(tag) as run:
        for block in range(int(sys.argv[3]),int(sys.argv[4])+1):
            keys={}
            for item in sched:
                if int(item['block'])!=block:continue
                a=item['arm'];k=item['run_id']+(sys.argv[5] if len(sys.argv)>5 else '')
                keys[a]=k
                run(k,item['prompt_id'],a,graph=int(a=='A'))
            validate(keys)
if __name__=='__main__':
    dict(smoke=smoke,prep=prep,pilot=pilot)[sys.argv[1]](sys.argv[2])
