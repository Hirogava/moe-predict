"""Independent resource and paired-accounting check, run after analysis.py."""
from pathlib import Path
import csv, json, hashlib, collections,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cold='--cold' in sys.argv
a=Path('analysis')/('cold' if cold else '.')
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
obs=read(a/'observations.csv')
ps=read(a/'paired.csv')
assert len(obs)==204 and len(set(o['run_id'] for o in obs))==204
s={}
for p in ps:
    rows=[r for r in obs if r['prompt_id']==p['prompt']]
    assert len(rows)==17
    for r in rows:
        path=Path('runs')/r['run_id']/'logits.bin'
        assert path.stat().st_size==50304*4
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['logits_sha']
        if r['arm'] in 'BCD':assert int(r['diff'])==0
    s[p['prompt']]=dict(hashes=len({r['logits_sha'] for r in rows}),
        miss_counts=sorted({int(r['miss']) for r in rows if r['arm'] in 'BCD'}),
        transfer_bytes=sorted({int(r['early'])+int(r['h2d']) for r in rows if r['arm'] in 'BCD'}))
g=np.loadtxt('logs/cold1-gpu.csv' if cold else 'logs/pilot1-gpu.csv',delimiter=',',skiprows=1,usecols=range(1,9))
telemetry={k:[float(min(v)),float(max(v))] for k,v in zip('degC smMHz memMHz gen width freeMiB powerW gpuPct'.split(),g.T)}
totals={}
for arm in 'BCD':
    rows=[r for r in obs if r['arm']==arm]
    totals[arm]={k:sum(int(r[k]) for r in rows) for k in 'hit miss h2d early d2d ready consumed no_miss attempt'.split()}
res=dict(checks=s,totals=totals,telemetry=telemetry,samples=len(g),active_link_samples=int(sum((g[:,3]==4)&(g[:,4]==16))))
(a/'audit.json').write_text(json.dumps(res,indent=2))
print('logits,miss,traffic variants',set((v['hashes'],len(v['miss_counts']),len(v['transfer_bytes'])) for v in s.values()))
print(totals,telemetry,len(g),res['active_link_samples'])
ink='#e2ecf6'
fig,axs=plt.subplots(1,2,figsize=(11,6),sharey=True)
fig.patch.set_facecolor('#101826')
fig.suptitle('E0   /   Задержка по запросам, мс   /   '+('Пустой кэш' if cold else 'Автозаполнение'),color=ink,weight='bold',size=15)
for ax,key,title in zip(axs,('','_p95'),('Медиана четырёх средних','95-й процентиль по 512 шагам')):
    ax.set_facecolor('#101826');ax.tick_params(colors=ink)
    for edge in ax.spines.values():edge.set_visible(False)
    ax.grid(axis='x',color='#26364b');ax.set_axisbelow(True)
    ax.set_title(title,color=ink,pad=14)
    for i,r in enumerate(ps):
        vals=[float(r[j+key]) for j in 'ABCD']
        ax.plot([min(vals),max(vals)],[i,i],color='#647f98',lw=1)
    for offset,(j,col) in enumerate(zip('ABCD',['#69bfff','#ffd574','#b7a0ed','#50ddce'])):
        ax.scatter([float(r[j+key]) for r in ps],np.arange(len(ps))+.105*(offset-1.5),color=col,s=24,label=j)
    ax.set_yticks(range(12),[r['prompt'] for r in ps])
axs[0].invert_yaxis()
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,labelcolor=ink)
fig.tight_layout(rect=(0,.06,1,.95));fig.savefig(a/'pairs.png',dpi=140)
