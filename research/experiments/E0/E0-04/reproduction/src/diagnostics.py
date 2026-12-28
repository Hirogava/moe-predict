from replay import *
import statistics as st
import math
def save(f,data):
    with open(Path('analysis',f+'.csv'),'w',encoding='utf8',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)
def run():
    report=[];cal=[];probes=[]
    for b in [768,1024,1025,1536]:
        for a in 'ABCFJDK':
            d=ROOT/f'c1_{b}_{a}'
            check(d.name)
            m=one(d/'metrics.csv');pol=one(d/'policy.csv')
            cal.append(dict(arm=a,**pol,**{v:m[v]for v in ['hit','miss','h2d','early','attempt','ready','unsafe','consumed','no_miss']}))
            if a not in GRID:continue
            k=ROOT/f'c1_diag_{b}_{a}'
            check(k.name)
            assert sha(d/'slots.bin')==sha(k/'slots.bin')
            assert sha(k/'logits.bin')==sha(ROOT/'c1S01gen/logits.bin')
            t=rows(k/'events.csv')
            mb=one(k/'metrics.csv')
            assert len(t)==int(mb['attempt'])
            assert sum(int(r['ready']) for r in t)==int(mb['ready'])
            probe=(k/'decisions.bin').read_bytes()
            for r in t:
                i=(int(r['step'])-1)*16+int(r['layer'])
                off=i*8+(int(r['rank'])-1)*4
                assert probe[off+2]==1 and probe[off+3]==int(r['ready'])
                probes.append(dict(budget=b,arm=a,**r))
            for rank in [0,*range(1,GRID[a][1]+1)]:
                sub=[r for r in t if rank==0 or int(r['rank'])==rank]
                v=dict(budget=b,arm=a,rank=rank,n=len(sub),ready=sum(int(r['ready'])for r in sub),
                    nonnegative_lead=sum(float(r['lead_us'])>=0 for r in sub))
                for key in ['transfer_us','lead_us']:
                    vv=sorted(float(r[key])for r in sub)
                    v[key+'_median']=st.median(vv)
                    for q in [5,95]:v[key+'_p'+str(q)]=vv[math.ceil(q*.01*len(vv))-1]
                report.append(v)
    save('calibration',cal);save('diagnostics',report);save('probes',probes)
    print(len(cal),'calibration runs',len(probes),'diagnostic transfers')
if __name__=='__main__':run()
