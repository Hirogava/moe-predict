from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
base=Path(__file__).resolve().parents[1]
a=base/'data'
out=base/'figures'
out.mkdir(exist_ok=True)
def table(f):
    with open(a/f,encoding='utf8') as fp:return list(csv.DictReader(fp))
summ=table('summary.csv')
pairs=table('paired.csv')
effects=table('effects.csv')
ink,dim,blue,teal,amber='#eef5fd','#b4c5d6','#819ebb','#52e3cd','#ffa56f'
plt.rcParams.update({'figure.facecolor':'#0b1321','axes.facecolor':'#0b1321','font.family':'DejaVu Sans',
'axes.labelcolor':ink,'text.color':ink,'axes.titlecolor':ink,'xtick.color':dim,'ytick.color':ink,'font.size':11})
def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#243247',linewidth=.75)
    ax.tick_params(length=0,pad=7)
def f(x):
    return str(x).replace('.',',') if ru else str(x)
def change(n):
    v=float(n);return f(f'{v:+.2f}%').replace('-','−')
for ru, suffix in [(False, ''), (True, '.ru')]:
    fig,(x,y)=plt.subplots(1,2,figsize=(12.8,5.25),gridspec_kw={'wspace':.23})
    fig.subplots_adjust(left=.17,right=.96,top=.75,bottom=.18)
    for ax in [x,y]:style(ax)
    fig.text(.032,.90,('E0-02    /    OLMoE Q4_K_M     ·     RTX 3060     ·     1 024 МиБ' if ru else 'E0-02    /    OLMoE Q4_K_M     ·     RTX 3060     ·     1,024 MiB'),size=16,weight='bold')
    x.set_title(('Время шага, мс   /   меньше лучше' if ru else 'Step time, ms   /   lower is better'),loc='left',pad=16)
    names=[('A   В графе' if ru else 'A   In graph'),('B   По запросу' if ru else 'B   On demand'),('D   Буфер' if ru else 'D   Buffer'),('E   Буфер + слот' if ru else 'E   Buffer + guard'),('F   Сразу в слот' if ru else 'F   Direct slot')]
    v=[float(r['mean_median_ms']) for r in summ]
    bars=x.barh(names,v,color=[blue,blue,blue,'#b497ff',teal],height=.62)
    x.bar_label(bars,labels=[f(f'{q:.3f}') for q in v],padding=6,color=ink)
    x.set_xlim(0,max(v)*1.25)
    x.invert_yaxis()
    y.set_title(('Сокращение времени F к E, %' if ru else 'Step time reduction, F vs E (%)'),loc='left',pad=16)
    for i,r in enumerate(pairs):
        z=float(r['FE_pct'])
        c=teal if z>0 else amber
        y.hlines(i,0,z,color=c,linewidth=1.5)
        y.scatter(z,i,color=c,s=28)
    y.set_yticks(range(len(pairs)),[r['prompt'] for r in pairs],fontsize=9)
    y.invert_yaxis()
    y.axvline(0,color=dim,linewidth=.8)
    y.axvline(float(effects[0]['gain']),color='#c2abff',ls='--',linewidth=1.3)
    fig.text(.032,.05,('12 запросов   /   4 повтора   /   128 измеряемых шагов' if ru else '12 prompts   /   4 repeats   /   128 timed steps'),color=dim)
    first=effects[0]
    fig.text(.57,.05,change(first['gain'])+('     ·     95% интервал  [' if ru else '     ·     95% interval  [')+change(first['low'])+'   '+change(first['high'])+']',color='#c2abff')
    fig.savefig(out/('comparison'+suffix+'.png'),dpi=150)
    plt.close(fig)
    fig,(x,y)=plt.subplots(1,2,figsize=(12,5.35),gridspec_kw={'wspace':.29})
    fig.subplots_adjust(left=.19,right=.96,top=.75,bottom=.18)
    fig.text(.035,.91,('E0-02    /    Парные сравнения по запросам' if ru else 'E0-02    /    Paired comparisons by prompt'),size=16,weight='bold')
    for ax,est,lo,hi,title,sign in [(x,'gain','low','high',('Сокращение времени шага, %' if ru else 'Step time reduction (%)'),1),(y,'p95_growth','p95_low','p95_high',('Рост p95, %' if ru else 'p95 increase (%)'),-1)]:
        style(ax)
        ax.set_title(title,loc='left',pad=14)
        ax.axvline(0,color=dim,lw=.9)
        for i,r in enumerate(effects):
            z=float(r[est])
            col=teal if z*sign>0 else amber
            ax.plot([float(r[lo]),float(r[hi])],[i,i],color=col,lw=2)
            ax.scatter(z,i,s=42,color=col,zorder=3)
        ax.set_yticks(range(len(effects)),[r['test']+'  /  '+r['base'] for r in effects])
        ax.invert_yaxis()
        ax.margins(x=.12,y=.10)
    fig.text(.035,.05,('Показаны средние и интервалы 95%. Бирюзовый цвет означает улучшение, оранжевый означает ухудшение.' if ru else 'Means with 95% intervals. Teal indicates improvement, orange indicates regression.'),color=dim,fontsize=10)
    fig.savefig(out/('effects'+suffix+'.png'),dpi=150)
    plt.close(fig)
