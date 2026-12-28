"""Replay the released timings, cache decisions and selection without a model."""
import sys,json,math,hashlib,tempfile,subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
assert __debug__, 'Enable assertions'
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here/'src'))
import analyze as report
import mechanism
from replay import rows,sha,check

data = here.parent/'data'
for line in (data/'SHA256SUMS').read_text().splitlines():
    digest,name = line.split('  ',1)
    assert sha(data/name)==digest,name
assert sha(data/'protocol.ru.txt')=='13f2da1c5a3c17bc9876b0654a5b8c569bf7746e02e7fa9aff07d435ff2b2893'
def equal(x,y):
    if x==y:return True
    try:return math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10)
    except ValueError:return False
def compare(name):
    old,new = rows(data/name),rows(report.out/name)
    assert len(old)==len(new)>0,name
    for a,b in zip(old,new):
        assert a.keys()==b.keys()
        for k in a:assert equal(a[k],b[k]),(name,k,a[k],b[k])
def digest(raw):return hashlib.sha256(raw).hexdigest()

with np.load(data/'traces.npz',allow_pickle=False) as archive:
    blobs={key:archive[key].tobytes() for key in archive.files}
assert all(k.split('_')[1]==digest(v) for k,v in blobs.items())
index={r['run_id']:r for r in rows(data/'trace_index.csv')}
def trace(k):
    return {f:blobs[index[k][f]] for f in ('ids','slots','decisions') if index[k][f]}
durations=defaultdict(list)
for row in rows(data/'steps.csv'):
    times=durations[row['run_id']]
    assert int(row['step'])==33+len(times) and int(row['ns'])>0
    times.append(int(row['ns']))
obs=[v for tag in 'SV' for v in rows(data/(tag+'_observations.csv'))]
schedule=rows(data/'inputs/schedule.csv')
assert len(schedule)==len(obs)==len(index)==len(durations)==464
assert [r['run_id'] for r in schedule]==[v['run_id']for v in obs]
lookup={v['run_id']:v for v in obs}
assert set(lookup)==set(index)==set(durations)
seen={}
gold={}
def load(s,k,arm):
    v=lookup[k].copy()
    assert v['arm']==arm and v['role']==s['arm'] and v['prompt_id']==s['prompt']
    assert all(v[f]==s[f] for f in ('phase','position','repeat','budget','block'))
    buf=trace(k)
    check(k,v,buf)
    p=v['prompt_id']
    assert gold.setdefault(p,v['logits_sha'])==v['logits_sha']
    cap=int((int(v['budget'])-int(v['reserve']))//7.265625)-1
    assert int(v['slots_per_pool'])==cap
    if arm!='A':
        assert digest(buf['slots'])==v['slot_sha'] and seen.setdefault(p,buf['ids'])==buf['ids']
        assert int(v['host_bytes'])==int(v['h2d'])+int(v['early'])
    ns=durations[k]
    assert len(ns)==128 and sum(ns)==int(v['elapsed_ns'])
    t=np.array(ns)/1e6
    assert equal(str(t.mean()),v['mean_ms']) and equal(str(sorted(t)[121]),v['p95_ms'])
    for key in ('block','repeat','position','page_faults','rss'):v[key]=int(v[key])
    for key in ('ram_min','global_gpu_delta_mib'):v[key]=float(v[key])
    v['mean_ms']=float(t.mean())
    return v,t

report.schedule=schedule
report.cfg=json.loads((data/'inputs/stand.json').read_text())['pilot']
report.budgets=report.cfg['budgets']
report.load=load
# Only the accepted order and public counters are replayable. System logs stay local.
report.audit_logs=lambda records:{}
report.events=[dict(event='start',cmd=v['run_id']) for v in obs]
for phase,blocks in [('S',32),('V',48)]:
    for n in range(1,blocks+1):
        block=[v for v in obs if v['phase']==phase and int(v['block'])==n]
        report.events.append(dict(event='accepted',phase=phase,block=n,prompt=block[0]['prompt_id'],
                                  budget=int(block[0]['budget']),keys=[v['run_id'] for v in block]))
with tempfile.TemporaryDirectory() as name:
    base=Path(name)
    report.out=mechanism.a=base/'analysis'
    report.out.mkdir()
    winner=report.choose(report.phase('S'))
    frozen=json.loads((data/'selection.json').read_text())
    for key in ('winners','eligible'):assert winner[key]==frozen[key]
    for b,scores in winner['scores'].items():
        for arm,v in scores.items():assert equal(v,frozen['scores'][b][arm])
    report.decide(report.phase('V',winner),winner)
    mechanism.decisions=lambda k:np.frombuffer(trace(k)['decisions'],dtype=np.uint8).reshape(160,16,2,4)[32:,:,:,:3]
    mechanism.run()
    subprocess.run([sys.executable,str(here/'src/robustness.py')],cwd=base,check=True)
    for tag in 'SV':
        a,b=[json.loads((folder/(tag+'_audit.json')).read_text()) for folder in (data,report.out)]
        for field in a.keys()-{'processes'}:assert a[field]==b[field],field
    for f in sorted(report.out.glob('*.csv')):compare(f.name)
checks=defaultdict(set)
audit=rows(data/'validation.csv')
for v in audit:checks[v['prompt']].add((v['logits_sha'],v['greedy_sha']))
assert len(audit)==73 and len(checks)==7 and all(len(g)==1 for g in checks.values())
print('OK 59392 step intervals, 120 comparisons, 73 audit hash records')
