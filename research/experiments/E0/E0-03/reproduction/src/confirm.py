"""Supplementary correctness only, after E0-03. Keep timing sample unchanged."""
from work import *
tag=sys.argv[1]
fields=['prompt','arm','count','logits_sha256','greedy_sha256','equal_to_A','slots_equal_to_B']
with worker(tag) as run,Path('analysis',tag+'.csv').open('x',newline='') as fp:
    w=csv.writer(fp,lineterminator='\n')
    w.writerow(fields)
    for i in range(1,13):
        p=f'P{i:02}'
        def file(a,n):return Path('runs',tag+p+a,n+'.bin')
        def digest(a,n):
            h=hashlib.sha256()
            with file(a,n).open('rb') as f:
                for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
            return h.hexdigest()
        for arm in 'ABFGH':
            k=tag+p+arm
            run(k,p,arm,graph=int(arm in 'AGH'),kind='audit')
            assert file(arm,'logits').stat().st_size==160*50304*4
            assert file(arm,'greedy').stat().st_size==160*4
            lg,gr=digest(arm,'logits'),digest(arm,'greedy')
            if arm=='A':base=lg,gr
            same=(lg,gr)==base
            slots=digest(arm,'slots')==digest('B','slots') if arm!='A' else None
            w.writerow([p,arm,160,lg,gr,same,slots]);fp.flush()
            assert same and slots is not False,(k,same,slots)
        assert digest('H','decisions')==digest('F','decisions')
        record('confirmed',prompt=p)
record('all_confirmed',tag=tag)
