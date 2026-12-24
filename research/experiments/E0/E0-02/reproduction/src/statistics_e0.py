"""Paired comparisons shared by fresh measurements and archive verification."""
import numpy as np


def calculate(records, groups, ps, arms, write):
    def estimates(omit=set()):
        result=[]
        for p in ps:
            line={'prompt':p}
            for arm in arms:
                xs=[(r,v) for r,v in groups[p,arm] if r['block'] not in omit]
                if not xs:break
                if not omit:assert len(xs)==4
                line[arm]=np.median([r['mean_ms'] for r,v in xs])
                line[arm+'_p95']=np.quantile(np.concatenate([v for r,v in xs]),.95,method='inverted_cdf')
            else:
                for x,y in ['FE','FD','ED','FB','FA','BA','DB']:
                    line[x+y+'_pct']=100*(1-line[x]/line[y])
                result.append(line)
        return result
    paired=estimates()
    write('paired.csv',paired)
    summary=[]
    for arm in arms:
        rr=[x for x in records if x['arm']==arm]
        t=np.mean([r[arm] for r in paired])
        s=dict(arm=arm,n=len(rr),mean_median_ms=t,rate_from_mean=1000/t,mean_p95=np.mean([r[arm+'_p95'] for r in paired]),
            ram_min=min(r['ram_min'] for r in rr),max_ws_gib=max(r['rss'] for r in rr)/2**30,
            gpu_delta_mib=max(r['global_gpu_delta_mib'] for r in rr),faults=sum(r['page_faults'] for r in rr))
        for k in ['hit','miss','bytes_host','early','d2d','attempt','ready','consumed','no_miss','unsafe']:
            s[k]=sum(int(r[k]) for r in rr) if arm!='A' else ''
        for k in ['bytes_host','early','d2d']:
            s[k+'_mib_per_step']=s[k]/len(rr)/128/2**20 if arm!='A' else ''
        summary.append(s)
    write('summary.csv',summary)
    idx=np.random.default_rng(20261224).integers(0,len(ps),(10000,len(ps)))
    fault_blocks={r['block'] for r in records if r['page_faults']}
    clean=estimates(fault_blocks)
    effects=[]
    for x,y in ['FE','FD','ED','FB','FA','BA','DB']:
        g=np.array([r[x+y+'_pct'] for r in paired])
        t=np.array([100*(r[x+'_p95']/r[y+'_p95']-1) for r in paired])
        lo,hi=np.percentile(g[idx].mean(axis=1),[2.5,97.5])
        l,h=np.percentile(t[idx].mean(axis=1),[2.5,97.5])
        effects.append(dict(test=x,base=y,win_count=int(sum(g>0)),gain=g.mean(),low=lo,high=hi,
            saved_ms=np.mean([r[y]-r[x] for r in paired]),p95_growth=t.mean(),p95_low=l,p95_high=h,
            sensitivity_gain=np.mean([r[x+y+'_pct'] for r in clean]) if clean else ''))
    write('effects.csv',effects)
    return fault_blocks, clean
