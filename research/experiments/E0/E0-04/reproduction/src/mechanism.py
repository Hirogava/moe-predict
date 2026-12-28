"""Post-selection decomposition of the change in early copy counts. No latency attribution."""
from pathlib import Path
from collections import Counter,defaultdict
import csv
import numpy as np
from replay import rows,ROOT
a=Path('analysis')
def save(f,rr):
    with open(a/f,'w',encoding='utf8',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rr[0]),lineterminator='\n')
        w.writeheader();w.writerows(rr)
def decisions(k):
    return np.fromfile(ROOT/k/'decisions.bin',np.uint8).reshape(160,16,2,4)[32:,:,:,:3]
def run():
    depth=[];width=[]
    for phase in ['S','V']:
        if not (a/(phase+'_observations.csv')).exists():continue
        groups=defaultdict(dict)
        for v in rows(a/(phase+'_observations.csv')):
            if v['arm'] in 'FJDK':
                groups[int(v['budget']),v['block']][v['arm']]=decisions(v['run_id'])
        for b in sorted({k for k,i in groups}):
            sub=[g for (budget,i),g in groups.items() if b==budget]
            for x,y in [('F','J'),('D','K')]:
                if not all(x in g and y in g for g in sub):continue
                single=np.stack([g[x]for g in sub]);double=np.stack([g[y]for g in sub])
                assert np.array_equal(single[:,:,:,0,:],double[:,:,:,0,:])
                v=double[:,:,:,1,2]
                width.append(dict(phase=phase,budget=b,base=x,test=y,blocks=len(sub),
                    first_sent=int((single[...,2]==1).sum()),second_candidates=int((v>0).sum()),
                    second_sent=int((v==1).sum()),second_active_veto=int((v==2).sum()),second_mid_veto=int((v==3).sum())))
            if phase!='S':continue
            for x,y in [('F','D'),('J','K')]:
                n=Counter()
                for g in sub:
                    left=g[x];right=g[y]
                    assert not right[:,:2,:,:].any()
                    n['lost_boundary']+=int((left[:,1,:,2]==1).sum())
                    n['short_sent']+=int((left[...,2]==1).sum())
                    n['deep_sent']+=int((right[...,2]==1).sum())
                    common1=left[:,2:,:,:];common2=right[:,2:,:,:]
                    assert np.array_equal(common1[...,:2],common2[...,:2])
                    p=common1[...,2];q=common2[...,2]
                    assert np.array_equal(p>0,q>0)
                    assert not ((p==2)&(q==1)).any()
                    n['blocked_under_both']+=int(((p==2)&(q>=2)).sum())
                    n['new_block']+=int(((p==1)&(q==2)).sum())
                    n['mid_only']+=int(((p==1)&(q==3)).sum())
                    n['common_sent']+=int(((p==1)&(q==1)).sum())
                loss=n['short_sent']-n['deep_sent']
                assert n['common_sent']==n['deep_sent'] and loss==n['lost_boundary']+n['new_block']+n['mid_only']
                depth.append(dict(budget=b,base=x,test=y,blocks=len(sub),**n,lost_copies=loss))
    save('depth_decomposition.csv',depth)
    save('width_decomposition.csv',width)
if __name__=='__main__':run()
