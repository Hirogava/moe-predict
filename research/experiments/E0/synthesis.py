"""Rebuild E0 summary tables. Use --figures to regenerate both languages."""
from pathlib import Path
import csv,sys,math,statistics
from collections import defaultdict
root=Path(__file__).resolve().parent
assert __debug__
def rows(f):
    with (root/f).open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def write(name,items):
    with (root/name).open('w',encoding='utf8',newline='')as fp:
        out=csv.DictWriter(fp,fieldnames=items[0],lineterminator='\n')
        out.writeheader()
        out.writerows(items)

def intervals(f):
    times=defaultdict(list)
    for r in rows(f):
        k=r['run_id']
        if 'ns' in r:
            assert int(r['step'])==33+len(times[k])
            times[k].append(int(r['ns']))
        else:
            assert k not in times
            times[k]=[int(r[f'step_{i}_ns']) for i in range(33,161)]
    assert all(len(v)==128 and min(v)>0 for v in times.values())
    return times

cold=intervals('E0-01/data/cold/steps.csv')
warm=intervals('E0-01/data/prefilled/steps.csv')
refs=set(cold)&set(warm)
assert len(refs)==12 and all(cold[k]==warm[k] for k in refs)
for series in ('cold','prefilled'):
    assert refs=={r['run_id'] for r in rows(f'E0-01/data/{series}/observations.csv') if r['arm']=='R'}
counts={'E0-01':len(cold)+len(warm)-2*len(refs)}
for name in ['E0-02','E0-03','E0-03.1','E0-04']:
    counts[name]=len(intervals(name+'/data/steps.csv'))
assert list(counts.values())==[384,240,240,384,464]
print('Cache-limited runs',counts,'total',sum(counts.values()),'intervals',128*sum(counts.values()))
print('Separate full-GPU references shared across E0-01 series',len(refs))
estimates=[]
for study,prefix,arm,label in [
    ('E0-01','cold/','D','D'),('E0-02','','F','F'),
    ('E0-03','','F','C1'),('E0-03','','H','G1'),
    ('E0-03.1','T6_','F','F'),('E0-03.1','T6_','K','K'),
    ('E0-04','V_','F','F'),('E0-04','V_','W','J')]:
    path=study+'/data/'+prefix
    def load(suffix):
        return [r for r in rows(path+suffix+'.csv') if r.get('budget','1024')=='1024']
    pp=load('paired')
    ee=load('effects')
    if study=='E0-03':
        fx,=[v for v in ee if v['metric']==arm+'A_pct']
        gain,lo,hi=[float(fx[k])for k in ('mean','low','high')]
    else:
        fx,=[v for v in ee if (v['test'],v['base'])==(arm,'A')]
        keys=('gain_pct','ci_low','ci_high') if study=='E0-01' else ('gain','low','high')
        gain,lo,hi=[float(fx[k])for k in keys]
    per=[100*(1-float(v[arm])/float(v['A'])) for v in pp]
    assert math.isclose(statistics.mean(per),gain,abs_tol=1e-10)
    tail=statistics.mean(100*(float(v[arm+'_p95'])/float(v['A_p95'])-1) for v in pp)
    estimates.append(dict(study=study,arm=label,csv_arm=arm,control='A',prompts=len(pp),
                          wins=sum(x>0 for x in per),saving_pct=gain,low=lo,high=hi,
                          p95_growth_pct=tail,source=path+'effects.csv'))
write('comparisons.csv',estimates)
for v in estimates:print(v['study'],v['arm'],*(round(v[k],2)for k in ('saving_pct','low','high','p95_growth_pct')))
if '--figures' not in sys.argv:sys.exit(0)

pp=[v for v in rows('E0-04/data/V_paired.csv') if v['budget']=='1024']
assert len(pp)==6
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
out=root/'figures'
out.mkdir(exist_ok=True)
bg,fg,dim,grid,teal,amber,accent='#0b1321','#edf6ff','#b3c5d6','#233449','#56e4ce','#ffae79','#c4aaff'
plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':bg,'font.family':'DejaVu Sans',
'text.color':fg,'axes.labelcolor':dim,'xtick.color':dim,'ytick.color':fg,'font.size':11})
def frame(ax):
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color=grid,linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:num(x,0)))
def num(x,prec=2):
    return f'{x:.{prec}f}'.replace('-','−').replace('.',L('.',','))
def title(t,sub):
    fig.text(.045,.911,t,weight='bold',size=18)
    fig.text(.045,.84,sub,color=dim,size=11)
def save(n):
    fig.savefig(out/(n+L('.png','.ru.png')),dpi=150)
    plt.close(fig)
for ru in [False,True]:
    def L(en,rus):return rus if ru else en
    fig,ax=plt.subplots(figsize=(12,6.6))
    fig.subplots_adjust(left=.235,right=.845,top=.76,bottom=.19)
    title(L('E0   /   Time saved vs stock in-graph caching','E0   /   Экономия времени относительно штатного кэша'),
          L('RTX 3060   /   1,024 MiB   /   Exact routes   /   Paired changes within each study','RTX 3060   /   1 024 МиБ   /   Точные маршруты   /   Парные изменения внутри каждого опыта'))
    frame(ax)
    ax.axvline(0,color=dim,lw=1)
    labels=L(['Staging','Direct','Host','GPU','Host','Fused GPU','1 candidate','2 candidates'],
             ['Буфер','Напрямую','CPU','GPU','CPU','Ядро GPU','1 кандидат','2 кандидата'])
    ys=[0,1.3,2.6,3.6,4.9,5.9,7.2,8.2]
    for i,(y,v) in enumerate(zip(ys,estimates)):
        if i in (0,1,3,5):ax.axhline(y+.65,color=grid,lw=1)
        color=teal if v['low']>0 else amber if v['high']<0 else accent
        ax.hlines(y,v['low'],v['high'],color=color,lw=3)
        ax.scatter(v['saving_pct'],y,s=52,color=color,zorder=4)
        ax.text(1.03,y,num(v['saving_pct'])+'%',va='center',color=color,weight='bold',transform=ax.get_yaxis_transform())
    ax.set_yticks(ys,[v['study']+'   /   '+k for v,k in zip(estimates,labels)])
    ax.set_xlim(-10,20)
    ax.set_ylim(8.8,-.6)
    fig.text(.045,.055,L('95% intervals. Right of zero means faster. Prompt sets and builds differ. Do not sum the savings.',
        'Интервалы 95%. Правее нуля шаг быстрее. Наборы запросов и сборки различаются. Проценты не складываются.'),color=dim,size=10)
    save('effects')
    fig,ax=plt.subplots(figsize=(12,5.7))
    fig.subplots_adjust(left=.115,right=.81,top=.715,bottom=.20)
    title(L('E0-04   /   How much time did the second candidate save?','E0-04   /   Сколько времени сэкономил второй кандидат?'),
        L('Held-out prompts   /   1,024 MiB   /   Step time in ms   /   Lower is better','Новые запросы   /   1 024 МиБ   /   Время шага в мс   /   Быстрее слева'))
    frame(ax)
    for i,v in enumerate(pp):
        a,b,c=[float(v[k])for k in 'AFW']
        ax.hlines(i,c,a,color='#657891',lw=2)
        ax.text(1.04,i,num(b-c,3)+L(' ms',' мс'),color=teal,weight='bold',transform=ax.get_yaxis_transform(),va='center')
    for k,j,color,marker in [('A',L('Stock','Штатный'),dim,'s'),('F',L('1 candidate','1 кандидат'),accent,'D'),('W',L('2 candidates','2 кандидата'),teal,'o')]:
        ax.scatter([float(v[k])for v in pp],range(len(pp)),label=j,s=59,marker=marker,color=color,zorder=3)
    ax.set_yticks(range(len(pp)),[v['prompt'] for v in pp])
    ax.set_ylim(5.55,-.55)
    ax.set_xlim(6.5,14)
    ax.legend(loc='upper left',bbox_to_anchor=(0,1.20),ncol=3,frameon=False,borderaxespad=0)
    ax.text(1.04,1.073,L('Saved vs 1','Экономия'),transform=ax.transAxes,color=dim)
    fig.text(.045,.05,L('The right column is the difference between one and two candidates for the same prompt.',
    'В правом столбце показана разница между одним и двумя кандидатами на одном запросе.'),color=dim,size=10)
    save('paired')
