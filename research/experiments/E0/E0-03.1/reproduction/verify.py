"""Recompute the paired comparisons and check decisions from public records."""
from pathlib import Path
import csv
from collections import defaultdict
import hashlib
import json
from tempfile import TemporaryDirectory
import numpy as np
from src.plan import reconstruct

if not __debug__:
    raise RuntimeError("Run without -O. These checks use assertions.")
data = Path(__file__).resolve().parents[1] / 'data'

def read(name):
    with (data/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def close(x, y):
    assert np.isclose(float(x), float(y), atol=1e-10, rtol=1e-10), (x,y)

def same(rows, field):
    assert rows and len({r[field] for r in rows}) == 1, field

for line in (data/'SHA256SUMS').read_text().splitlines():
    expected, path = line.split('  ')
    assert sha((data/path).read_bytes()) == expected, path

steps = defaultdict(list)
for row in read('steps.csv'):
    a = steps[row['run_id']]
    assert int(row['step']) == 33 + len(a) and int(row['ns']) > 0
    a.append(int(row['ns']))

# Reconstruct the cache from actual layer order, then check the first miss and the active-slot guard.
stats = {}
hashes = {}
with np.load(data/'traces.npz', allow_pickle=False) as t, TemporaryDirectory() as name:
    folder = Path(name)
    for p in sorted({key.split('_')[0] for key in t.files}):
        for kind, field in [('ids','route_sha'), ('slots','slots_sha'), ('decisions','decisions_sha')]:
            raw = t[p+'_'+kind].tobytes()
            (folder/(kind+'.bin')).write_bytes(raw)
            hashes[p,field] = sha(raw)
        _, stats[p] = reconstruct(folder)

used = set()
def phase(name, arms, repeat, n, seed, winner='', reruns=None):
    prefix = name+'_' if name else ''
    schedule = [s for s in read('inputs/schedule.csv') if s.get('phase','') == name]
    obs = read(prefix+'observations.csv')
    assert len(obs) == len(schedule) == n*repeat*len(arms)
    groups = defaultdict(list)
    blocks = defaultdict(list)
    faults = set()
    for s, r in zip(schedule,obs):
        k, p, a, b = (r[f] for f in ('run_id','prompt_id','arm','block'))
        assert k == s['run_id'] + (reruns or {}).get(name+'-'+b, '')
        assert k not in used and a in arms and a == s['arm'].replace('W', winner)
        used.add(k)
        assert all(r[f] == s[f] for f in ['prompt_id','block','repeat','position'])
        dt = np.array(steps[k], dtype=np.int64)
        assert len(dt) == 128 and dt.sum() == int(r['elapsed_ns'])
        close(dt.mean()/1e6, r['mean_ms'])
        close(np.sort(dt)[121]/1e6, r['p95_ms'])
        assert int(r['read_bytes']) == int(r['eos']) == 0
        if int(r['page_faults']):
            faults.add(b)
        if a != 'A':
            assert int(r['d2d']) == int(r['diff']) == 0
            assert int(r['hit'])+int(r['miss']) == 16384
            for field in ('route_sha','slots_sha'):
                assert r[field] == hashes[p,field]
            assert int(r['miss']) == stats[p]['miss']
            assert int(r['h2d'])+int(r['early']) == int(r['bytes_host']) == stats[p]['bytes']
            if a not in 'BG':
                assert r['decisions_sha'] == hashes[p,'decisions_sha']
                for field in ('attempt','unsafe','no_miss'):
                    assert int(r[field]) == stats[p][field]
            loading = a not in 'BGP'
            assert int(r['early']) == (stats[p]['early'] if loading else 0)
            assert int(r['consumed']) == (stats[p]['attempt'] if loading else 0)
        blocks[b].append(r)
        groups[p,a].append((b,dt/1e6))
    assert len(blocks) == n*repeat
    for block in blocks.values():
        same(block,'prompt_id')
        same(block,'logits_sha')
        assert sorted(r['arm'] for r in block) == sorted(arms)
    prompts = sorted({p for p,a in groups})
    assert len(prompts) == n and all(len(g) == repeat for g in groups.values())

    def aggregate(omit):
        estimates = []
        for p in prompts:
            row = {'prompt':p}
            for a in arms:
                runs = [v for b,v in groups[p,a] if b not in omit]
                if not runs:
                    break
                row[a] = np.median([v.mean() for v in runs])
                row[a+'_p95'] = np.quantile(np.concatenate(runs), .95, method='inverted_cdf')
            else:
                estimates.append(row)
        return estimates

    pairs, clean = aggregate(set()), aggregate(faults)
    golden = read(prefix+'paired.csv')
    assert len(golden) == len(pairs) == n
    for r, ref in zip(pairs,golden):
        assert r['prompt'] == ref['prompt']
        for field in set(r)-{'prompt'}:
            close(r[field],ref[field])
    for r in read(prefix+'summary.csv'):
        arm = r['arm']
        close(np.mean([p[arm] for p in pairs]),r['mean_ms' if name else 'mean_median_ms'])
        close(np.mean([p[arm+'_p95'] for p in pairs]),r['p95_ms' if name else 'mean_p95'])
    idx = np.random.default_rng(seed).integers(0,n,(10000,n))

    def estimate(fn):
        v = np.array([fn(r) for r in pairs])
        ci = np.percentile(v[idx].mean(axis=1),[2.5,97.5])
        return v.mean(), *ci, int((v>0).sum()), np.mean([fn(r) for r in clean])
    print(name or 'E0-03',len(obs),'runs',len(blocks),'blocks',len(faults),'blocks with page faults')
    return estimate

mapping=json.loads((data/'reruns.json').read_text())
selected=json.loads((data/'selection.json').read_text())

def check(name, arms, repeat=2, n=8, winner=''):
    estimate=phase(name,arms,repeat,n,20261226,winner,mapping)
    results={}
    for row in read(name+'_effects.csv'):
        x,y=row['test'],row['base']
        result=estimate(lambda r:100*(1-r[x]/r[y]))
        for field,v in zip(('gain','low','high','wins','sensitivity'),result):
            close(row[field],v)
        for fields,fn in [(('saved_ms','ms_low','ms_high'),lambda r:r[y]-r[x]),
                          (('p95_growth','p95_low','p95_high'),lambda r:100*(r[x+'_p95']/r[y+'_p95']-1))]:
            for field,v in zip(fields,estimate(fn)):
                close(row[field],v)
        results[x+y]=result[0]
        if name=='T6':
            print(x+'/'+y, '%.4f%% [%.4f, %.4f]' % result[:3])
    return results

check('T2','QHF')
screen=check('T134','GPHKLF')
hybrid=check('T5','FHY')
w='K' if screen['KH']>=screen['LH'] else 'L'
assert selected['winner']==w
assert not selected['hybrid'] and min(hybrid['YF'],hybrid['YH'])<=0
for k in ('KH','LH','YF','YH'):
    close(selected[k],(screen|hybrid)[k])
check('T6','AFH'+w,4,12,w)
audits=read('validation.csv')
assert len(audits)==61
for tag,p in {(a['tag'],a['prompt']) for a in audits}:
    records=[a for a in audits if (a['tag'],a['prompt'])==(tag,p)]
    same(records,'logits_sha')
    same(records,'greedy_sha')
assert used==set(steps) and len(used)==384
print('OK',len(used)*128,'step intervals')
