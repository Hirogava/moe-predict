"""Aggregate independent S01 timings. Never mix diagnostic and timed series."""
from pathlib import Path
from statistics import median
import csv,math,json,datetime as dt

def rows(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))

def save(name,rr):
    with open(Path('analysis',name),'w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rr)

def generate(tags):
    report=[]
    detail=[]
    for tag,arms in tags:
        base=Path('runs')
        for k in arms:
            folder=base/(tag+'diag'+k)
            one,=rows(folder/'metrics.csv')
            gpu=k!='F'
            table=rows(folder/('gpu.csv' if gpu else 'events.csv'))
            entries={(int(r['step']),int(r['layer'])):r for r in table}
            assert len(entries)==2048
            events=[]
            for (step,layer),src in sorted(entries.items()):
                if int(src['next_expert'])<0:continue
                dst=entries[step,layer+1]
                if gpu:
                    def us(row,key):return (int(row[key+'_ns'])-int(src['start_ns']))/1000
                    plan=us(src,'planned')
                    done=us(src,'done')
                    window=done-plan
                    demand=us(dst,'demand')
                    ready=done<=demand
                    bound=us(dst,'assigned' if k=='L' else 'before')
                    assert bound>=done and done>=plan>=0,(k,step,layer)
                    # L includes assignment and changed dependency: no comparable wait.
                    wait=bound-demand if k!='L' else None
                    lead=demand-done
                else:
                    plan=int(src['plan_ns'])/1000
                    window=float(src['h2d_us'])
                    ready=bool(int(dst['ready']))
                    wait=float(dst['wait_us'])
                    lead=None
                events.append(dict(tag=tag,arm=k,step=step,source=layer,expert=src['next_expert'],
                                   ready=int(ready),plan_us=plan,load_window_us=window,
                                   wait_window_us=wait,lead_us=lead))
            assert sum(r['ready'] for r in events)==int(one['ready'])
            assert len(events)==int(one['attempt'])==int(one['consumed'])
            detail.extend(events)
            item=dict(tag=tag,arm=k,attempts=len(events),ready=int(one['ready']),
                      ready_pct=int(one['ready'])*100/len(events))
            for col in ['plan_us','load_window_us','wait_window_us','lead_us']:
                v=sorted(r[col] for r in events if r[col] is not None)
                item[col+'_median']=median(v) if v else ''
                item[col+'_p95']=v[math.ceil(.95*len(v))-1] if v else ''
            report.append(item)
    save('diagnostics.csv',report)
    save('diagnostic_events.csv',detail)
    return report

def elapsed():
    ev=[json.loads(line) for line in Path('logs/protocol.jsonl').read_text().splitlines()]
    start={r['cmd'].split()[0]:dt.datetime.fromisoformat(r['time']) for r in ev if r['event']=='start'}
    end={r['msg'].split()[1]:dt.datetime.fromisoformat(r['time']) for r in ev if r['event']=='end'}
    info=[]
    for k in ('prepS','prepR'):
        for label in ('gen','trace','offline'):
            keys=[v for v in end if v.startswith(k) and v.endswith(label)]
            if keys:
                info.append(dict(stage=k,kind=label,runs=len(keys),seconds=sum((end[v]-start[v]).total_seconds() for v in keys)))
    save('preparation.csv',info)

if __name__=='__main__':
    generate([('s2','FQH'),('s134','FHKL'),('hybS','FHY')])
    elapsed()
