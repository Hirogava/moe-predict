"""Render E0-03 charts from the collected CSV files. No device or model needed."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import sys
ru = '--ru' in sys.argv
base = Path(__file__).resolve().parents[1]
a = base/'data'
def label(en, russian):
    return russian if ru else en

def table(f):
    with open(a/f,encoding='utf8') as fp:return list(csv.DictReader(fp))

ink,dim,grey,teal,amber,purple='#ecf4ff','#b4c5d6','#819ebb','#52e3cd','#ffa56f','#b8a0ff'
plt.rcParams.update({'figure.facecolor':'#0b1321','axes.facecolor':'#0b1321','font.family':'DejaVu Sans',
'axes.labelcolor':ink,'text.color':ink,'axes.titlecolor':ink,'xtick.color':dim,'ytick.color':ink,'font.size':11})

def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#243247',linewidth=.75)
    ax.tick_params(length=0,pad=7)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:fmt(n,2).rstrip('0').rstrip(',.' )))

def fmt(n,d=3):
    return f'{float(n):.{d}f}'.replace('.',',' if ru else '.').replace('-','−')

def save(fig,file):
    if ru:
        file = file.replace('.png','.ru.png')
    fig.savefig(base/'figures'/file,dpi=150)
    plt.close(fig)

def comparison():
    summary={v['arm']:v for v in table('summary.csv')}
    pairs=table('paired.csv')
    effects={v['metric']:v for v in table('effects.csv')}
    fig,(x,y)=plt.subplots(1,2,figsize=(13.5,5.9),gridspec_kw={'wspace':.31})
    fig.subplots_adjust(left=.17,right=.96,top=.75,bottom=.22)
    for ax in [x,y]:style(ax)
    fig.text(.028,.905,label('E0-03    /    OLMoE Q4_K_M     ·     RTX 3060     ·     1,024 MiB','E0-03    /    OLMoE Q4_K_M     ·     RTX 3060     ·     1 024 МиБ'),size=16,weight='bold')
    x.set_title(label('Time per step, ms   /   lower is better','Время шага, мс   /   меньше лучше'),loc='left',pad=16)
    names=[label('A   Stock','A   Штатный'),label('C0   On demand','C0   По запросу'),label('C1   Prefetch','C1   Предзагрузка'),label('G0   On demand','G0   По запросу'),label('G1   Prefetch','G1   Предзагрузка')]
    v=[float(summary[k]['mean_median_ms']) for k in 'ABFGH']
    bars=x.barh(names,v,color=[grey,grey,teal,grey,purple],height=.62)
    x.bar_label(bars,labels=[fmt(q) for q in v],padding=6,color=ink)
    x.set_xlim(0,max(v)*1.24)
    x.invert_yaxis()
    y.set_title(label('Savings from prefetch, ms per step','Экономия от предзагрузки, мс/шаг'),loc='left',pad=16)
    for i,r in enumerate(pairs):
        c,g=float(r['FB_ms']),float(r['HG_ms'])
        y.hlines(i,c,g,color=grey,linewidth=1.5)
        y.scatter(c,i,color=teal,s=28,zorder=3)
        y.scatter(g,i,color=purple,s=28,zorder=3)
    y.set_yticks(range(len(pairs)),[r['prompt'] for r in pairs],fontsize=9)
    y.invert_yaxis()
    y.axvline(0,color=dim,linewidth=.8)
    y.margins(x=.09)
    y.text(0,-.14,'●  C0 − C1   /   CPU',color=teal,transform=y.transAxes)
    y.text(.5,-.14,'●  G0 − G1   /   GPU',color=purple,transform=y.transAxes)
    fig.text(.028,.107,label('12 prompts   /   4 repeats   /   128 steps','12 запросов   /   4 повтора   /   128 шагов'),color=dim)
    fig.text(.028,.052,label('Exact hint one layer ahead','Точная подсказка на один слой вперёд'),color=dim)
    obj=effects['interaction_ms']
    fig.text(.56,.052,label('GPU − CPU savings   ','Разность GPU − CPU   ')+fmt(obj['mean'])+label(' ms     ·     95%  [',' мс     ·     95%  [')+fmt(obj['low'])+' … '+fmt(obj['high'])+']',color=ink)
    save(fig,'comparison.png')

def interval():
    effects={v['metric']:v for v in table('effects.csv')}
    fig,(x,y)=plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={'wspace':.34})
    fig.subplots_adjust(left=.14,right=.96,top=.75,bottom=.20)
    fig.text(.035,.905,label('E0-03    /    Paired effects across prompts','E0-03    /    Парные сравнения по запросам'),size=16,weight='bold')
    for ax,key,title,sign in [(x,'pct',label('Step time reduction, %','Сокращение времени шага, %'),1),(y,'tail',label('p95 increase, %','Рост p95, %'),-1)]:
        style(ax)
        ax.set_title(title,loc='left',pad=14)
        ax.axvline(0,color=dim,lw=.9)
        for i,k in enumerate(['HG','FB','HF','HA','FA','GB','GA']):
            r=effects[k+'_'+key]
            v=float(r['mean'])
            col=teal if v*sign>0 else amber
            ax.plot([float(r['low']),float(r['high'])],[i,i],color=col,lw=2)
            ax.scatter(v,i,s=42,color=col,zorder=3)
        ax.set_yticks(range(7),['G1 / G0','C1 / C0','G1 / C1','G1 / A','C1 / A','G0 / C0','G0 / A'])
        ax.invert_yaxis()
        ax.margins(x=.12,y=.10)
    fig.text(.035,.087,label('C   host scheduling      ·      G   GPU graph scheduling      ·      A   stock path','C   управление на CPU      ·      G   управление в графе GPU      ·      A   штатный режим'),color=dim,fontsize=10)
    fig.text(.035,.037,label('0   on demand     /     1   with prefetch      ·      Means and 95% intervals. Teal indicates improvement.','0   без предзагрузки     /     1   с предзагрузкой      ·      Средние и интервалы 95%. Бирюзовый цвет означает улучшение.'),color=dim,fontsize=10)
    save(fig,'effects.png')

def timeline():
    data=table('timeline.csv')
    diag=table('diagnostics.csv')[0]
    pair=[next(r for r in data if int(r['ready'])==k) for k in [1,0]]
    fig,(x,y)=plt.subplots(2,1,figsize=(12.3,6.6),gridspec_kw={'hspace':.64})
    fig.subplots_adjust(left=.19,right=.95,top=.77,bottom=.19)
    fig.text(.035,.91,label('E0-03    /    When does the GPU finish a prefetch?','E0-03    /    Когда GPU заканчивает раннюю загрузку?'),size=16,weight='bold')
    fig.text(.035,.845,label('Separate diagnostic run on S01, path G1. Zero marks demand at the next layer.','Отдельная диагностика S01, режим G1. Ноль на шкале соответствует запросу следующего слоя.'),color=dim)
    for ax,row in zip([x,y],pair):
        style(ax)
        a0,plan,end,join=[float(row[k])-float(row['demand_us']) for k in ['start_us','planned_us','done_us','joined_us']]
        ax.barh([2,1,0],[plan-a0,end-plan,join],left=[a0,plan,0],height=.56,color=[purple,teal,amber])
        ax.set_yticks([2,1,0],[label('Planning','Планирование'),label('Transfer','Загрузка'),label('Synchronization','Синхронизация')])
        ax.set_ylim(-.6,2.6)
        ax.axvline(0,color=ink,lw=1,ls='--')
        ax.set_xlim(min(-100,a0-60),max(join+60,85))
        title=label('Step ','Шаг ')+row['step']+label('   /   layers ','   /   слои ')+row['source']+' → '+row['target']
        end_label=(label('Early by ','Запас ') if end<=0 else label('Late by ','Опоздание '))+fmt(abs(end),1)+label(' µs',' мкс')
        ax.set_title(title,loc='left',pad=10)
        ax.set_title(end_label,loc='right',pad=10,color=teal if end<=0 else amber)
    fig.text(.035,.087,label('First on-time and first late copy. Times in microseconds. The two axes use different scales.','Показаны первая своевременная и первая опоздавшая копии. Время в мкс. Шкалы различаются.'),color=dim,fontsize=10)
    fig.text(.035,.04,label('Ready at demand   ','Готовы к запросу   ')+diag['ready']+label(' of ',' из ')+diag['n']+label('     ·     Median transfer window   ','     ·     Медиана окна загрузки   ')+fmt(diag['load_window_us_median'],1)+label(' µs',' мкс'),color=ink)
    save(fig,'timeline.png')

if __name__=='__main__':
    comparison()
    interval()
    timeline()
