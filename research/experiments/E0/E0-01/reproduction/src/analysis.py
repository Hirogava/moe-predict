"""Paired prompt-level descriptive analysis of completed E0 measurements only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json,csv,hashlib,sys
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cold='--cold' in sys.argv
a=Path('analysis')/('cold' if cold else '.')
a.mkdir(exist_ok=True)
def table(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
 with open(a/p,'w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
cfg=json.loads(Path('inputs/stand.json').read_text())
schedule=table('inputs/schedule.csv')
assert len(schedule)==192
overrides=json.loads((a/'reruns.json').read_text()) if (a/'reruns.json').exists() else {}
settings=json.loads(Path('analysis/settings.json').read_text())
def one(key,p,arm):
 d=Path('runs')/key
 m,=table(d/'metrics.csv')
 assert m['arm']==arm and m['prompt_id']==p and m['run_id']==key and m['kind']=='time'
 res=json.loads((d/'manifest.json').read_text())
 ab=table(d/'steps.csv')
 assert [int(r['step']) for r in ab]==list(range(32,161))
 ns=np.diff([int(r['ns']) for r in ab])
 assert sum(ns)==int(m['elapsed_ns']) and min(ns)>0
 vals=ns/1e6
 if arm in 'BCD':
  assert (d/'ids.bin').read_bytes()==Path('routes',p+'.ids').read_bytes()
  assert int(m['counts'])==2560 and int(m['miss'])+int(m['hit'])==16384 and int(m['miss'])>0
 if arm=='D':
  assert int(m['attempt'])+int(m['no_miss'])==1920 and int(m['attempt'])==int(m['consumed'])
  assert int(m['early'])==int(m['d2d'])>0
 if arm=='A':
  assert int(m['graph'])==settings['graph'] and float(m['share'])==settings['share']
 if arm!='R':
  assert res['ram_min']>=1 and res['rss']<=5*2**30 and res['global_gpu_delta_mib']<=3072
 return dict(**m,t_ms=vals.mean(),steps_s=1000/vals.mean(),p95_ms=np.quantile(vals,.95,method='inverted_cdf'),ram_min=res['ram_min'],rss=res['rss'],gpu_delta_mib=res['global_gpu_delta_mib'],read_bytes=res['read_bytes'],page_faults=res['page_faults'],h2d_mib_step=(int(m['h2d'])+int(m['early']))/128/2**20 if arm in 'BCD' else '',logits_sha=hashlib.sha256((d/'logits.bin').read_bytes()).hexdigest()),vals
by={};records=[]
for s in schedule:
 p=s['prompt_id'];arm=s['arm'];k=s['run_id']+overrides.get(s['block'],'-cold' if cold else '')
 row,v=one(k,p,arm);records.append(row);by.setdefault((p,arm),[]).append((row,v))
ps=sorted(set(r['prompt_id'] for r in records))
assert len(ps)==12
for p in ps:
 row,v=one(sys.argv[1]+p,p,'R');records.append(row);by[p,'R']=[(row,v)]
save('observations.csv',records)
out=[];summary=[]
for p in ps:
 r={'prompt':p}
 for arm in 'ABCDR':
  pairs=by[p,arm];assert len(pairs)==(1 if arm=='R' else 4)
  r[arm]=np.median([item['t_ms'] for item,v in pairs])
  r[arm+'_p95']=np.quantile(np.concatenate([v for item,v in pairs]),.95,method='inverted_cdf')
 r['net_pct']=100*(1-r['D']/r['B'])
 r['cost_ms']=r['C']-r['B'];r['saved_ms']=r['C']-r['D']
 out.append(r)
save('paired.csv',out)
for arm in 'ABCDR':
 rr=[r for r in records if r['arm']==arm]
 t=np.mean([r[arm] for r in out])
 summary.append(dict(arm=arm,n=len(rr),mean_median_ms=t,rate_from_mean=1000/t,mean_p95=np.mean([r[arm+'_p95'] for r in out]),h2d_mib_step=np.mean([r['h2d_mib_step'] for r in rr]) if arm in 'BCD' else '',ram_min=min(r['ram_min'] for r in rr),max_rss=max(r['rss'] for r in rr),max_gpu_delta=max(r['gpu_delta_mib'] for r in rr),read_bytes=sum(r['read_bytes'] for r in rr),pf=sum(r['page_faults'] for r in rr)))
save('summary.csv',summary)
rng=np.random.default_rng(20261223);idx=rng.integers(0,12,(10000,12))
cs=[]
for left,right in [('D','B'),('D','C'),('C','B'),('D','A'),('D','R')]:
 g=np.array([100*(1-r[left]/r[right]) for r in out]);tail=np.array([100*(r[left+'_p95']/r[right+'_p95']-1) for r in out])
 lo,hi=np.percentile(g[idx].mean(axis=1),[2.5,97.5])
 l,h=np.percentile(tail[idx].mean(axis=1),[2.5,97.5])
 cs.append(dict(test=left,base=right,gain_pct=g.mean(),ci_low=lo,ci_high=hi,wins=int(sum(g>0)),p95_growth=tail.mean(),p95_lo=l,p95_hi=h))
save('effects.csv',cs)
d=[r for r in records if r['arm']=='D']
def total(k):return sum(int(r[k]) for r in d)
balance=dict(attempts=total('attempt'),ready=total('ready'),used=total('consumed'),no_miss=total('no_miss'),all_misses=total('miss'),early_bytes=total('early'),d2d_bytes=total('d2d'),distinct_last_logits_per_prompt_BCD={p:len({item['logits_sha'] for arm in 'BCD' for item,v in by[p,arm]}) for p in ps})
(a/'balance.json').write_text(json.dumps(balance,indent=2))
print((a/'summary.csv').read_text(),(a/'effects.csv').read_text(),balance)
fig,(x,y)=plt.subplots(1,2,figsize=(11.5,5.5),gridspec_kw={'width_ratios':[1,1.3]})
fig.patch.set_facecolor('#101826');ink='#e2ecf6'
for ax in [x,y]:
 ax.set_facecolor('#101826');ax.tick_params(colors=ink)
 for edge in ax.spines.values():edge.set_visible(False)
 ax.grid(axis='x',color='#26364b');ax.set_axisbelow(True)
fig.suptitle('E0   /   OLMoE Q4_K_M   ·   RTX 3060   ·   1 024 МиБ   ·   '+('Пустой кэш' if cold else 'Автозаполнение'),color=ink,weight='bold',size=15)
bars=x.barh(['A  Штатный','B  Контроль','C  Резерв','D  Подсказка','R  Вся модель'],[v['mean_median_ms'] for v in summary],color=['#89a5bb','#89a5bb','#b7a0ed','#50ddce','#647f98'])
x.invert_yaxis();x.bar_label(bars,fmt='%.2f',padding=5,color=ink);x.margins(x=.18)
x.set_title('Время шага, мс   /   меньше лучше',color=ink,pad=13)
g=[r['net_pct'] for r in out];yy=np.arange(len(ps))
y.axvline(0,color=ink,lw=.8);y.scatter(g,yy,c=['#50ddce' if i>0 else '#fd9673' for i in g],s=45,zorder=4)
y.set_yticks(yy,ps);y.invert_yaxis();y.set_title('Сокращение времени D к B, %',color=ink,pad=13)
y.axvline(np.mean(g),color='#ad9dea',linestyle='--',label='Среднее %.2f%%'%np.mean(g))
y.legend(loc='lower center',bbox_to_anchor=(.5,-.22),labelcolor=ink,frameon=False)
fig.text(.02,.025,'A/B/C/D по 4 повтора. R вне лимита, по 1 прогону. Фиксированные входные токены.',color=ink,fontsize=9)
fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(a/'e0.png',dpi=150)
