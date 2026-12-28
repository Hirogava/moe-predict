from work import *
tag=sys.argv[1]
def sha(k,f):
    with open(Path('runs',k,f+'.bin'),'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def policy(k):
    with open(Path('runs',k,'policy.csv')) as fp:return next(csv.DictReader(fp))
with worker(tag) as run:
    p='S01'
    prepare(run,p,tag)
    baseline=None
    for b in [1024,1025,768,1536]:
        keys={}
        for a in 'FABCJDK':
            k=f'{tag}_{b}_{a}'
            run(k,p,a,graph=int(a=='A'),kind='audit',budget=b)
            t=policy(k); m=row(k)
            assert m['eos']=='0' and m['attempt']==m['consumed'] and int(m['d2d'])==0
            assert int(t['slots0'])==(0 if a=='A' else int((b-int(t['reserve']))//7.265625)-1)
            if baseline is None:baseline=k
            assert sha(k,'logits')==sha(baseline,'logits') and sha(k,'greedy')==sha(baseline,'greedy')
            if a in 'CJDK':assert sha(k,'slots')==sha(keys['F'],'slots')
            keys[a]=k
            record('pilot',key=k,slots=t['slots0'],peak=t['peak'],mid=t['mid'],unsafe=m['unsafe'],ready=m['ready'])
        record('calibrated',budget=b)
    for b in [1024,1025,768,1536]:
        for a in 'FJDK':
            k=f'{tag}_diag_{b}_{a}'
            run(k,p,a,kind='diag',budget=b)
            ref=f'{tag}_{b}_{a}'
            assert sha(k,'slots')==sha(ref,'slots')
            assert Path('runs',ref,'decisions.bin').read_bytes()[::4]==Path('runs',k,'decisions.bin').read_bytes()[::4]
            assert sha(k,'logits')==sha(tag+'S01gen','logits')
    record('calibration_ok',tag=tag)
