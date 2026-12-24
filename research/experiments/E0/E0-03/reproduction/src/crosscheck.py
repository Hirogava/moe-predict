"""Second implementation from raw timestamps using only the standard library.
Run after analyze.py and confirm.py. Verifies the saved digest table for full logits.
"""
from pathlib import Path
from statistics import median, mean
from math import isclose
import csv, json, hashlib, sys

def rows(path):
    with open(path, newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))

def digest(f):
    with f.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()

def close(x,y):
    assert isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-10),(x,y)

assert __debug__
a=Path('analysis')
schedule=rows('inputs/schedule.csv')
verify=rows(a/'verify1.csv')
assert len(verify)==60
assert len(schedule)==240
reruns=json.loads(Path('reruns.json').read_text()) if Path('reruns.json').exists() else {}
ms={}
p95={}
for p in sorted(set(r['prompt_id'] for r in schedule)):
    audit=[r for r in verify if r['prompt']==p]
    assert set(r['arm'] for r in audit)==set('ABFGH')
    assert len(set((r['logits_sha256'],r['greedy_sha256']) for r in audit))==1
    assert all(r['equal_to_A']=='True' and int(r['count'])==160 for r in audit)
    assert all(r['slots_equal_to_B']=='True' for r in audit if r['arm']!='A')
    for r in audit:
        folder=Path('runs')/('verify1'+p+r['arm'])
        for name in ['logits','greedy']:
            file=folder/(name+'.bin')
            if name=='greedy' or '--full' in sys.argv:
                assert digest(file)==r[name+'_sha256']
    ms[p],p95[p]={},{}
    for k in 'ABFGH':
        times=[]
        intervals=[]
        for r in schedule:
            if r['prompt_id']!=p or r['arm']!=k:continue
            base=Path('runs')/(r['run_id']+reruns.get(r['block'],''))
            stamps=[int(row['ns']) for row in rows(base/'steps.csv')]
            assert len(stamps)==129
            times.append((stamps[-1]-stamps[0])/128000000)
            intervals.extend(v-u for u,v in zip(stamps,stamps[1:]))
        assert len(times)==4 and min(intervals)>0
        ms[p][k]=median(times)
        p95[p][k]=sorted(intervals)[486]/1000000
assert len(ms)==12
for row in rows(a/'paired.csv'):
    p=row['prompt']
    for k in 'ABFGH':
        close(row[k],ms[p][k])
        close(row[k+'_p95'],p95[p][k])
effects={'interaction_ms':mean((r['G']-r['H'])-(r['B']-r['F']) for r in ms.values())}
for x,y in ['HG','FB','HF','HA','FA','GB','GA']:
    effects[x+y+'_ms']=mean(r[y]-r[x] for r in ms.values())
    effects[x+y+'_pct']=mean(100*(1-r[x]/r[y]) for r in ms.values())
    effects[x+y+'_tail']=mean(100*(r[x]/r[y]-1) for r in p95.values())
published=rows(a/'effects.csv')
assert len(published)==len(effects)
for row in published:close(row['mean'],effects[row['metric']])
print('Checked 240 timings, 60 validation records and 22 estimates. Full logit files checked:', '--full' in sys.argv)
