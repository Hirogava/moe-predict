"""Only diagnostic S01 passes are used for device timing breakdowns."""
from pathlib import Path
import csv
import numpy as np

def load(tag,name):
    with open(Path('runs')/('s1'+tag+'diag')/name,newline='') as f:
        return {(int(row['step']),int(row['layer'])):row for row in csv.DictReader(f)}

def generate(write):
    gpu=load('H','gpu.csv')
    off=load('G','gpu.csv')
    cpu=load('F','events.csv')
    assert len(gpu)==len(off)==len(cpu)==2048
    timeline=[]
    for step in range(33,161):
        base=int(gpu[step,0]['demand_ns'])
        for l in range(15):
            cand=gpu[step,l]
            demand=gpu[step,l+1]
            def us(r,key):return (int(r[key+'_ns'])-base)/1000
            assert int(cand['next_expert'])==int(cpu[step,l]['next_expert'])
            if int(cand['next_expert'])<0:continue
            begin,plan,done=[us(cand,k) for k in ('start','planned','done')]
            request,joined=[us(demand,k) for k in ('demand','before')]
            assert done<=joined and begin<=plan<=done and request<=joined
            timeline.append(dict(step=step,source=l,target=l+1,expert=int(cand['next_expert']),
                bytes=int(cand['bytes']),start_us=begin,planned_us=plan,done_us=done,
                demand_us=request,joined_us=joined,plan_window_us=plan-begin,
                load_window_us=done-plan,lead_us=request-done,join_window_us=joined-request,
                idle_join_us=(int(off[step,l+1]['before_ns'])-int(off[step,l+1]['demand_ns']))/1000,
                ready=int(done<=request),cpu_ready=int(cpu[step,l+1]['ready']),
                cpu_window_us=float(cpu[step,l]['h2d_us']),cpu_wait_us=float(cpu[step,l+1]['wait_us'])))
    write('timeline.csv',timeline)
    summary=[]
    for l in [-1,*range(15)]:
        rr=[r for r in timeline if l==-1 or r['source']==l]
        info=dict(layer=l,n=len(rr),ready=sum(r['ready'] for r in rr),cpu_ready=sum(r['cpu_ready'] for r in rr))
        for key in ['plan_window_us','load_window_us','lead_us','join_window_us','idle_join_us','cpu_window_us','cpu_wait_us']:
            v=[r[key] for r in rr]
            info[key+'_median']=np.median(v) if v else ''
            info[key+'_p95']=np.quantile(v,.95,method='inverted_cdf') if v else ''
        info['join_sum_per_step_us']=sum(r['join_window_us'] for r in rr)/128
        summary.append(info)
    write('diagnostics.csv',summary)
    for arm,col in [('F','cpu_ready'),('H','ready')]:
        with open(Path('runs')/('s1'+arm+'diag')/'metrics.csv') as file:
            recorded=next(csv.DictReader(file))
        assert summary[0]['n']==int(recorded['attempt'])
        assert summary[0][col]==int(recorded['ready'])
